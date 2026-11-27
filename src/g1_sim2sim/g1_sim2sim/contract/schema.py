"""Versioned G1 23-DoF contract, observation assembly, and PD actuation.

The YAML contract is the single source of truth for joint order, PD gains,
default pose, observation scales, and timing. MuJoCo, the ROS 2 bridge, the
ONNX policy runner, and the Isaac Lab adapter must all consume this module
instead of re-declaring layout constants.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Self

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

EXPECTED_NUM_JOINTS = 23
_CONTRACT_RELATIVE_PATH = Path("configs/contract/g1_23dof_contract.yaml")


class JointContractSpec(BaseModel):
    """Per-joint parameters in canonical order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    kp: PositiveFloat
    kd: PositiveFloat
    tau_limit: PositiveFloat
    q_default: float = 0.0


class ObservationLayoutSpec(BaseModel):
    """Scale factors for the six observation terms (before concatenation)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_ang_vel_scale: PositiveFloat = 0.25
    projected_gravity_scale: PositiveFloat = 1.0
    cmd_vel_scale: tuple[float, float, float]
    dof_pos_scale: PositiveFloat = 1.0
    dof_vel_scale: PositiveFloat = 0.05
    prev_action_scale: PositiveFloat = 1.0

    @field_validator("cmd_vel_scale")
    @classmethod
    def _validate_cmd_scale(
        cls, value: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        if any(scale <= 0.0 for scale in value):
            raise ValueError("cmd_vel_scale entries must be positive")
        return value


class G1Contract(BaseModel):
    """Top-level contract loaded from ``g1_23dof_contract.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    obs_dim: PositiveInt
    physics_dt: PositiveFloat
    control_hz: PositiveFloat
    decimation: PositiveInt
    action_scale: PositiveFloat
    observation: ObservationLayoutSpec
    joints: tuple[JointContractSpec, ...]

    @field_validator("joints")
    @classmethod
    def _validate_joint_roster(
        cls, joints: tuple[JointContractSpec, ...]
    ) -> tuple[JointContractSpec, ...]:
        if len(joints) != EXPECTED_NUM_JOINTS:
            raise ValueError(
                f"expected {EXPECTED_NUM_JOINTS} joints, got {len(joints)}"
            )
        names = [joint.name for joint in joints]
        if len(set(names)) != len(names):
            raise ValueError("joint names must be unique")
        return joints

    @model_validator(mode="after")
    def _validate_derived_contract(self) -> Self:
        expected_obs_dim = 9 + 3 * len(self.joints)
        if self.obs_dim != expected_obs_dim:
            raise ValueError(
                f"obs_dim must be 9 + 3*num_joints = {expected_obs_dim}, "
                f"got {self.obs_dim}"
            )
        control_dt = self.physics_dt * self.decimation
        if not math.isclose(control_dt, 1.0 / self.control_hz, rel_tol=1e-9):
            raise ValueError(
                "physics_dt * decimation must equal 1 / control_hz; got "
                f"{control_dt} vs {1.0 / self.control_hz}"
            )
        return self

    @property
    def num_joints(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(joint.name for joint in self.joints)

    @property
    def q_default(self) -> NDArray[np.float64]:
        return np.asarray([joint.q_default for joint in self.joints], dtype=np.float64)

    @property
    def observation_slices(self) -> dict[str, slice]:
        """Deterministic byte-offset-style slices for the 78-D observation."""
        n = self.num_joints
        return {
            "base_ang_vel": slice(0, 3),
            "projected_gravity": slice(3, 6),
            "cmd_vel": slice(6, 9),
            "dof_pos": slice(9, 9 + n),
            "dof_vel": slice(9 + n, 9 + 2 * n),
            "prev_action": slice(9 + 2 * n, 9 + 3 * n),
        }

    def joint_index(self, name: str) -> int:
        try:
            return self.joint_names.index(name)
        except ValueError as exc:
            raise KeyError(f"unknown joint {name!r}") from exc


def _observation_layout_payload(contract: G1Contract) -> dict[str, dict[str, Any]]:
    """Serialize the exact observation term offsets, dimensions, and scales."""
    layout = contract.observation
    slices = contract.observation_slices

    def term(name: str, scale: float | list[float]) -> dict[str, Any]:
        section = slices[name]
        return {
            "offset": int(section.start),
            "dim": int(section.stop - section.start),
            "scale": scale,
        }

    return {
        "base_ang_vel": term("base_ang_vel", float(layout.base_ang_vel_scale)),
        "projected_gravity": term(
            "projected_gravity", float(layout.projected_gravity_scale)
        ),
        "cmd_vel": term("cmd_vel", [float(value) for value in layout.cmd_vel_scale]),
        "dof_pos": term("dof_pos", float(layout.dof_pos_scale)),
        "dof_vel": term("dof_vel", float(layout.dof_vel_scale)),
        "prev_action": term("prev_action", float(layout.prev_action_scale)),
    }


class PolicyMetadataSidecar(BaseModel):
    """Portable policy metadata shipped next to an ONNX policy.

    The sidecar is validated against :class:`G1Contract` before inference so a
    policy trained with a different joint order or observation width cannot be
    silently executed.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    policy_id: str = ""
    policy_name: str = Field(min_length=1)
    variant_name: str = "custom"
    seed: int | None = None
    onnx_sha256: str = ""
    engine_origin: str = "mjlab_mujoco"
    obs_dim: PositiveInt
    action_dim: PositiveInt = EXPECTED_NUM_JOINTS
    joint_names: tuple[str, ...]
    q_default: tuple[float, ...] = ()
    kp: tuple[float, ...] = ()
    kd: tuple[float, ...] = ()
    tau_limit: tuple[float, ...] = ()
    action_scale: PositiveFloat
    control_hz: PositiveFloat
    physics_dt: PositiveFloat = 0.001
    decimation: PositiveInt = 20
    obs_layout: dict[str, dict[str, Any]] = Field(default_factory=dict)
    source: str = "other"
    notes: str = ""

    @field_validator("onnx_sha256")
    @classmethod
    def _validate_onnx_sha256(cls, value: str) -> str:
        if value and (
            len(value) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in value)
        ):
            raise ValueError("onnx_sha256 must be a 64-character hexadecimal digest")
        return value.lower()

    def validate_against(self, contract: G1Contract) -> Self:
        """Raise ``ValueError`` if this sidecar is incompatible with ``contract``."""
        if self.obs_dim != contract.obs_dim:
            raise ValueError(
                f"policy obs_dim {self.obs_dim} does not match contract obs_dim "
                f"{contract.obs_dim}"
            )
        if self.action_dim != contract.num_joints:
            raise ValueError(
                f"policy action_dim {self.action_dim} does not match contract "
                f"num_joints {contract.num_joints}"
            )
        if tuple(self.joint_names) != contract.joint_names:
            raise ValueError(
                "policy joint order does not match the contract joint order"
            )
        if not math.isclose(self.action_scale, contract.action_scale, rel_tol=1e-9):
            raise ValueError(
                f"policy action_scale {self.action_scale} does not match contract "
                f"action_scale {contract.action_scale}"
            )
        if not math.isclose(self.control_hz, contract.control_hz, rel_tol=1e-9):
            raise ValueError(
                f"policy control_hz {self.control_hz} does not match contract "
                f"control_hz {contract.control_hz}"
            )
        if not math.isclose(
            self.physics_dt, contract.physics_dt, rel_tol=1e-12, abs_tol=0.0
        ):
            raise ValueError(
                f"policy physics_dt {self.physics_dt} does not match contract "
                f"physics_dt {contract.physics_dt}"
            )
        if self.decimation != contract.decimation:
            raise ValueError(
                f"policy decimation {self.decimation} does not match contract "
                f"decimation {contract.decimation}"
            )

        expected_vectors = {
            "q_default": contract.q_default,
            "kp": np.asarray([joint.kp for joint in contract.joints]),
            "kd": np.asarray([joint.kd for joint in contract.joints]),
            "tau_limit": np.asarray([joint.tau_limit for joint in contract.joints]),
        }
        for name, expected in expected_vectors.items():
            values = getattr(self, name)
            if len(values) != contract.num_joints:
                raise ValueError(
                    f"policy {name} has {len(values)} entries, expected "
                    f"{contract.num_joints}"
                )
            if not np.allclose(
                np.asarray(values, dtype=np.float64),
                np.asarray(expected, dtype=np.float64),
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError(f"policy {name} does not match the contract")

        expected_layout = _observation_layout_payload(contract)
        if self.obs_layout != expected_layout:
            raise ValueError(
                "policy obs_layout does not match the contract observation layout"
            )
        return self

    @classmethod
    def from_contract(
        cls,
        contract: G1Contract,
        *,
        policy_name: str,
        policy_id: str | None = None,
        variant_name: str = "custom",
        seed: int | None = None,
        onnx_sha256: str = "",
        engine_origin: str = "mjlab_mujoco",
        source: str = "other",
        notes: str = "",
    ) -> Self:
        return cls(
            policy_id=policy_id if policy_id is not None else policy_name,
            policy_name=policy_name,
            variant_name=variant_name,
            seed=seed,
            onnx_sha256=onnx_sha256,
            engine_origin=engine_origin,
            obs_dim=contract.obs_dim,
            action_dim=contract.num_joints,
            joint_names=contract.joint_names,
            q_default=tuple(float(value) for value in contract.q_default),
            kp=tuple(float(joint.kp) for joint in contract.joints),
            kd=tuple(float(joint.kd) for joint in contract.joints),
            tau_limit=tuple(float(joint.tau_limit) for joint in contract.joints),
            action_scale=contract.action_scale,
            control_hz=contract.control_hz,
            physics_dt=contract.physics_dt,
            decimation=contract.decimation,
            obs_layout=_observation_layout_payload(contract),
            source=source,
            notes=notes,
        )

    def to_json(self, *, indent: int | None = None) -> str:
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, payload: str) -> Self:
        return cls.model_validate_json(payload)


def default_contract_path() -> Path:
    """Locate the installed contract, falling back to the source tree."""
    override = os.environ.get("G1_CONTRACT_PATH")
    if override:
        return Path(override).expanduser()

    try:
        from ament_index_python.packages import get_package_share_directory

        installed = (
            Path(get_package_share_directory("g1_sim2sim")) / _CONTRACT_RELATIVE_PATH
        )
        if installed.is_file():
            return installed
    except Exception:
        # Contract math must also work outside a sourced ROS 2 environment.
        pass

    source = Path(__file__).resolve().parents[2] / _CONTRACT_RELATIVE_PATH
    if source.is_file():
        return source

    raise FileNotFoundError("could not locate g1_23dof_contract.yaml")


def load_contract(path: str | Path | None = None) -> G1Contract:
    """Load and validate a contract YAML file."""
    contract_path = Path(path) if path is not None else default_contract_path()
    with contract_path.open("r", encoding="utf-8") as stream:
        payload: Any = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"contract {contract_path} must contain a YAML mapping")
    return G1Contract.model_validate(payload)


def _normalized_quaternion_wxyz(quaternion: ArrayLike) -> NDArray[np.float64]:
    quat = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    if quat.shape != (4,):
        raise ValueError(f"quaternion must have shape (4,), got {quat.shape}")
    norm = float(np.linalg.norm(quat))
    if norm < 1e-12:
        raise ValueError("quaternion norm must be non-zero")
    return quat / norm


def quat_rotate_inverse_wxyz(
    quaternion_wxyz: ArrayLike, vector: ArrayLike
) -> NDArray[np.float64]:
    """Rotate a world-frame vector into the body frame.

    MuJoCo quaternions are ``[w, x, y, z]``. The input quaternion is normalized
    before use, and the returned vector is ``float64``.
    """
    w, x, y, z = _normalized_quaternion_wxyz(quaternion_wxyz)
    vec = np.asarray(vector, dtype=np.float64).reshape(-1)
    if vec.shape != (3,):
        raise ValueError(f"vector must have shape (3,), got {vec.shape}")

    # Rotation matrix body -> world (Hamilton convention).
    rotation = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return rotation.T @ vec


def compute_projected_gravity(quaternion_wxyz: ArrayLike) -> NDArray[np.float64]:
    """Return gravity ``[0, 0, -1]`` expressed in the pelvis body frame."""
    return quat_rotate_inverse_wxyz(quaternion_wxyz, (0.0, 0.0, -1.0))


def _vector(name: str, value: ArrayLike, length: int) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def assemble_observation(
    base_ang_vel: ArrayLike,
    projected_gravity: ArrayLike,
    cmd_vel: ArrayLike,
    dof_pos: ArrayLike,
    dof_vel: ArrayLike,
    prev_action: ArrayLike,
    contract: G1Contract | None = None,
) -> NDArray[np.float32]:
    """Assemble the deterministic 78-D float32 policy observation.

    Inputs are in raw physics units and canonical joint order. Scaling is
    applied here exactly once. The output order is::

        [base_ang_vel*0.25, projected_gravity, cmd_vel*[2,2,0.25],
         (q-q_default), dq*0.05, prev_action]

    Note that ``dof_pos`` is the raw canonical joint position; the default-pose
    subtraction is part of the contract and is applied inside this function.
    This matches the benchmark definition ``(q - q_default) * 1.0``.
    """
    resolved = contract if contract is not None else load_contract()
    n = resolved.num_joints
    layout = resolved.observation

    angular_velocity = _vector("base_ang_vel", base_ang_vel, 3)
    gravity = _vector("projected_gravity", projected_gravity, 3)
    command = _vector("cmd_vel", cmd_vel, 3)
    positions = _vector("dof_pos", dof_pos, n)
    velocities = _vector("dof_vel", dof_vel, n)
    actions = _vector("prev_action", prev_action, n)

    observation = np.concatenate(
        [
            angular_velocity * layout.base_ang_vel_scale,
            gravity * layout.projected_gravity_scale,
            command * np.asarray(layout.cmd_vel_scale, dtype=np.float64),
            (positions - resolved.q_default) * layout.dof_pos_scale,
            velocities * layout.dof_vel_scale,
            actions * layout.prev_action_scale,
        ]
    ).astype(np.float32)

    if observation.shape != (resolved.obs_dim,):
        raise RuntimeError(
            f"assembled observation has shape {observation.shape}, "
            f"expected ({resolved.obs_dim},)"
        )
    return observation


def compute_pd_target_torque(
    q: ArrayLike,
    dq: ArrayLike,
    action: ArrayLike,
    contract: G1Contract | None = None,
) -> NDArray[np.float32]:
    """Compute the clipped joint torque from the raw policy action.

    ``tau = clip(Kp * (q_default + action_scale * action - q) - Kd * dq,
    -tau_limit, tau_limit)``, evaluated per joint in canonical order.
    """
    resolved = contract if contract is not None else load_contract()
    n = resolved.num_joints
    positions = _vector("q", q, n)
    velocities = _vector("dq", dq, n)
    actions = _vector("action", action, n)

    kp = np.asarray([joint.kp for joint in resolved.joints], dtype=np.float64)
    kd = np.asarray([joint.kd for joint in resolved.joints], dtype=np.float64)
    tau_limit = np.asarray(
        [joint.tau_limit for joint in resolved.joints], dtype=np.float64
    )

    target = resolved.q_default + resolved.action_scale * actions
    torque = kp * (target - positions) - kd * velocities
    return np.clip(torque, -tau_limit, tau_limit).astype(np.float32)
