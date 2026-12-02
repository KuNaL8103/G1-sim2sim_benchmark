"""Headless CPU MuJoCo environment for the 23-DoF G1 humanoid.

The wrapper owns only simulation state and the contract-defined PD law. It does
not depend on ROS, wall-clock timers, ONNX Runtime, or rendering. One call to
``step`` advances exactly one 50 Hz policy-control interval (20 physics steps at
1 kHz), with torque recomputed at every 1 kHz substep.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..disturbances.injector import DisturbanceInjector

from ..contract.schema import (
    G1Contract,
    assemble_observation,
    compute_pd_target_torque,
    compute_projected_gravity,
    load_contract,
    quat_rotate_inverse_wxyz,
)

_DEFAULT_SCENE_RELATIVE_PATH = Path("mjcf") / "scene.xml"


@dataclass(slots=True)
class G1SimState:
    """Typed simulator snapshot at a 50 Hz control boundary."""

    sim_time: float
    pelvis_pos: NDArray[np.float64]
    pelvis_quat_wxyz: NDArray[np.float64]
    base_lin_vel_body: NDArray[np.float64]
    base_ang_vel_body: NDArray[np.float64]
    base_lin_acc_body: NDArray[np.float64]
    projected_gravity: NDArray[np.float64]
    joint_pos: NDArray[np.float64]
    joint_vel: NDArray[np.float64]
    applied_torque: NDArray[np.float64]
    prev_action: NDArray[np.float32]
    is_fallen: bool


def _default_scene_path() -> Path:
    override = os.environ.get("G1_SCENE_PATH")
    if override:
        return Path(override).expanduser()

    try:
        from ament_index_python.packages import get_package_share_directory

        installed = (
            Path(get_package_share_directory("g1_description"))
            / _DEFAULT_SCENE_RELATIVE_PATH
        )
        if installed.is_file():
            return installed
    except Exception:
        pass

    source = (
        Path(__file__).resolve().parents[4]
        / "src"
        / "g1_description"
        / _DEFAULT_SCENE_RELATIVE_PATH
    )
    if source.is_file():
        return source

    raise FileNotFoundError("could not locate g1_description/mjcf/scene.xml")


def _validated_vector(name: str, value: np.ndarray | None, length: int) -> np.ndarray:
    if value is None:
        raise ValueError(f"{name} must not be None")
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array.copy()


class G1MujocoSim:
    """Deterministic MuJoCo rollout with contract PD actuation."""

    def __init__(
        self,
        scene_path: str | Path | None = None,
        contract_path: str | Path | None = None,
    ) -> None:
        self.scene_path = (
            Path(scene_path) if scene_path is not None else _default_scene_path()
        )
        self.contract: G1Contract = load_contract(contract_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)

        self._validate_model_contract()

        self._home_key_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "home"
        )
        if self._home_key_id < 0:
            raise ValueError("MJCF is missing the required 'home' keyframe")

        self._num_joints = self.contract.num_joints
        self._qpos_joint_slice = slice(7, 7 + self._num_joints)
        self._qvel_joint_slice = slice(6, 6 + self._num_joints)
        self._accel_slice = self._sensor_slice("imu_accel", 3)

        if not math.isclose(
            float(self.model.opt.timestep),
            float(self.contract.physics_dt),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "MJCF timestep does not match contract physics_dt: "
                f"{self.model.opt.timestep} vs {self.contract.physics_dt}"
            )
        if not np.allclose(
            self.home_qpos[self._qpos_joint_slice],
            self.contract.q_default,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                "MJCF home keyframe joint positions do not match contract " "q_default"
            )

        self.seed: int | None = None
        self.rng = np.random.default_rng(None)
        self.prev_action = np.zeros(self._num_joints, dtype=np.float32)
        self.last_step_peak_torque = np.zeros(self._num_joints, dtype=np.float64)
        self.disturbance_injector: DisturbanceInjector | None = None
        self.reset()

    @property
    def home_qpos(self) -> NDArray[np.float64]:
        """Return a copy of the MJCF `home` keyframe qpos."""
        return np.asarray(
            self.model.key_qpos[self._home_key_id], dtype=np.float64
        ).copy()

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self.contract.joint_names

    def _validate_model_contract(self) -> None:
        if (self.model.nq, self.model.nv, self.model.nu) != (30, 29, 23):
            raise ValueError(
                "unexpected G1 dimensions: "
                f"nq={self.model.nq}, nv={self.model.nv}, nu={self.model.nu}"
            )

        joint_names = []
        for joint_id in range(self.model.njnt):
            if int(self.model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            if name is None:
                raise ValueError(f"unnamed hinge joint at id {joint_id}")
            joint_names.append(name)
        if tuple(joint_names) != self.contract.joint_names:
            raise ValueError("MJCF hinge joint order does not match the YAML contract")

        actuator_names = tuple(
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
            for actuator_id in range(self.model.nu)
        )
        if actuator_names != self.contract.joint_names:
            raise ValueError("MJCF actuator order does not match the YAML contract")

        for index, name in enumerate(self.contract.joint_names):
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if int(self.model.jnt_qposadr[joint_id]) != 7 + index:
                raise ValueError(f"joint {name} is not at qpos index {7 + index}")
            if int(self.model.jnt_dofadr[joint_id]) != 6 + index:
                raise ValueError(f"joint {name} is not at qvel index {6 + index}")

    def _sensor_slice(self, name: str, expected_dim: int) -> slice:
        sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sensor_id < 0:
            raise ValueError(f"MJCF is missing sensor {name!r}")
        dimension = int(self.model.sensor_dim[sensor_id])
        if dimension != expected_dim:
            raise ValueError(
                f"sensor {name!r} has dimension {dimension}, expected {expected_dim}"
            )
        address = int(self.model.sensor_adr[sensor_id])
        return slice(address, address + dimension)

    def attach_disturbance(self, injector: DisturbanceInjector) -> None:
        """Attach the one disturbance injector that owns this simulator.

        The injector constructor calls this method. A second, different
        injector is rejected so two disturbance owners cannot mutate the same
        model state concurrently.
        """
        if (
            self.disturbance_injector is not None
            and self.disturbance_injector is not injector
        ):
            raise ValueError("a different disturbance injector is already attached")
        self.disturbance_injector = injector

    def detach_disturbance(
        self, injector: DisturbanceInjector | None = None
    ) -> None:
        """Detach the injector (optionally only if it is the given instance)."""
        if injector is not None and self.disturbance_injector is not injector:
            return
        self.disturbance_injector = None

    def reset(
        self,
        seed: int | None = None,
        qpos_override: np.ndarray | None = None,
        qvel_override: np.ndarray | None = None,
    ) -> G1SimState:
        """Reset to the home keyframe, optionally overriding full state vectors."""
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key_id)
        self.data.ctrl[:] = 0.0

        if qpos_override is not None:
            self.data.qpos[:] = _validated_vector(
                "qpos_override", qpos_override, self.model.nq
            )
        if qvel_override is not None:
            self.data.qvel[:] = _validated_vector(
                "qvel_override", qvel_override, self.model.nv
            )

        self.prev_action = np.zeros(self._num_joints, dtype=np.float32)
        self.last_step_peak_torque = np.zeros(self._num_joints, dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)
        return self.get_raw_state()

    def step(self, raw_action: np.ndarray) -> G1SimState:
        """Advance one 50 Hz control interval of ``decimation`` physics steps.

        With no injector, or an injector at severity zero, the original nominal
        loop is executed unchanged. With an active disturbance the overlapping
        hooks run inside the same 1 kHz substep loop: the held policy action is
        passed through the delay FIFO, due pushes are applied, the effective PD
        gains are used, and torques are clipped exactly as in the nominal path.
        """
        action = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        if action.shape != (self._num_joints,):
            raise ValueError(
                f"raw_action must have shape ({self._num_joints},), "
                f"got {action.shape}"
            )
        if not np.all(np.isfinite(action)):
            raise ValueError("raw_action contains non-finite values")

        injector = self.disturbance_injector
        if injector is None or injector.is_noop:
            self._step_nominal(action)
        else:
            self._step_disturbed(action, injector)

        # The observation contract's prev_action is always the requested policy
        # action, never the delayed actuator action.
        self.prev_action = action.copy()
        return self.get_raw_state()

    def _step_nominal(self, action: NDArray[np.float32]) -> None:
        """Original unconditional contract PD loop (no disturbance hooks)."""
        self.last_step_peak_torque.fill(0.0)
        for _ in range(int(self.contract.decimation)):
            torque = compute_pd_target_torque(
                self.data.qpos[self._qpos_joint_slice],
                self.data.qvel[self._qvel_joint_slice],
                action,
                contract=self.contract,
            )
            self.data.ctrl[:] = torque
            np.maximum(
                self.last_step_peak_torque,
                np.abs(torque),
                out=self.last_step_peak_torque,
            )
            mujoco.mj_step(self.model, self.data)

    def _step_disturbed(
        self,
        action: NDArray[np.float32],
        injector: DisturbanceInjector,
    ) -> None:
        """Disturbance-aware substep loop with effective decimation."""
        self.last_step_peak_torque.fill(0.0)
        for _ in range(int(injector.effective_decimation)):
            applied_action = injector.transform_action(action)
            injector.before_physics_substep()
            torque = injector.compute_torque(
                self.data.qpos[self._qpos_joint_slice],
                self.data.qvel[self._qvel_joint_slice],
                applied_action,
            )
            self.data.ctrl[:] = torque
            np.maximum(
                self.last_step_peak_torque,
                np.abs(torque),
                out=self.last_step_peak_torque,
            )
            mujoco.mj_step(self.model, self.data)

    def step_control_decimated(self, raw_action: np.ndarray) -> G1SimState:
        """Alias for :meth:`step`; advances one 20 ms control interval."""
        return self.step(raw_action)

    def get_raw_state(self) -> G1SimState:
        """Read the latest MuJoCo state into a typed snapshot."""
        pelvis_pos = np.asarray(self.data.qpos[0:3], dtype=np.float64).copy()

        quat = np.asarray(self.data.qpos[3:7], dtype=np.float64).copy()
        norm = float(np.linalg.norm(quat))
        if norm < 1e-12:
            raise RuntimeError("pelvis quaternion has zero norm")
        quat /= norm

        lin_vel_world = np.asarray(self.data.qvel[0:3], dtype=np.float64).copy()
        base_lin_vel_body = quat_rotate_inverse_wxyz(quat, lin_vel_world)
        # Free-joint rotational velocity is already in the pelvis body frame.
        # Using qvel (not the lagging gyro sensordata) keeps observations
        # state-consistent for teacher-forced golden-trace replay.
        base_ang_vel_body = np.asarray(self.data.qvel[3:6], dtype=np.float64).copy()
        base_lin_acc_body = np.asarray(
            self.data.sensordata[self._accel_slice], dtype=np.float64
        ).copy()
        projected_gravity = compute_projected_gravity(quat)

        joint_pos = np.asarray(
            self.data.qpos[self._qpos_joint_slice], dtype=np.float64
        ).copy()
        joint_vel = np.asarray(
            self.data.qvel[self._qvel_joint_slice], dtype=np.float64
        ).copy()
        applied_torque = np.asarray(self.data.ctrl[: self._num_joints]).copy()
        is_fallen = bool(pelvis_pos[2] < 0.35 or projected_gravity[2] > -0.5)

        return G1SimState(
            sim_time=float(self.data.time),
            pelvis_pos=pelvis_pos,
            pelvis_quat_wxyz=quat,
            base_lin_vel_body=base_lin_vel_body,
            base_ang_vel_body=base_ang_vel_body,
            base_lin_acc_body=base_lin_acc_body,
            projected_gravity=projected_gravity,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            applied_torque=applied_torque,
            prev_action=self.prev_action.copy(),
            is_fallen=is_fallen,
        )

    def get_observation(self, cmd_vel: np.ndarray) -> NDArray[np.float32]:
        """Assemble the 78-D contract observation for the latest state."""
        command = np.asarray(cmd_vel, dtype=np.float64).reshape(-1)
        if command.shape != (3,):
            raise ValueError(f"cmd_vel must have shape (3,), got {command.shape}")
        if not np.all(np.isfinite(command)):
            raise ValueError("cmd_vel contains non-finite values")

        state = self.get_raw_state()
        return assemble_observation(
            state.base_ang_vel_body,
            state.projected_gravity,
            command,
            state.joint_pos,
            state.joint_vel,
            self.prev_action,
            contract=self.contract,
        )
