"""Validated external-policy deployment contracts and compatibility audit.

An external policy is never assumed to share the native G1 deployment contract.
Every external artifact must ship a YAML contract that describes its own robot
joint roster, observation layout, action semantics, actuator profile, inference
signature, and provenance. This module validates that metadata and compares it
with the canonical target contract *without* weakening either contract.

The external contract is deliberately separate from
:class:`g1_sim2sim.contract.schema.G1Contract` and
:class:`g1_sim2sim.contract.schema.PolicyMetadataSidecar`. A native sidecar that
claims a different joint order is still rejected by the native runner.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence, Self

import numpy as np
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)

from ..contract import G1Contract

ADAPTER_SCHEMA_VERSION = "1.0"
SUPPORTED_OBSERVATION_TERMS: tuple[str, ...] = (
    "base_lin_vel",
    "base_ang_vel",
    "projected_gravity",
    "velocity_command",
    "joint_pos_rel",
    "joint_vel_rel",
    "prev_action",
    "quaternion",
    "gait_phase",
)
SUPPORTED_TERM_DIMS: dict[str, int | None] = {
    "base_lin_vel": 3,
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "velocity_command": 3,
    "joint_pos_rel": None,
    "joint_vel_rel": None,
    "prev_action": None,
    "quaternion": 4,
    "gait_phase": 2,
}

COMPATIBLE = "compatible"
COMPATIBLE_WITH_EXPLICIT_ADAPTER = "compatible_with_explicit_adapter"
REQUIRES_ROBOT_MODEL_CHANGE = "requires_robot_model_change"
REQUIRES_UNSUPPORTED_OBSERVATIONS = "requires_unsupported_observations"
REQUIRES_UNSUPPORTED_ACTUATOR_SEMANTICS = (
    "requires_unsupported_actuator_semantics"
)
INSUFFICIENT_METADATA = "insufficient_metadata"
UNVERIFIED_TRAINING_BACKEND = "unverified_training_backend"
ARTIFACT_UNAVAILABLE = "artifact_unavailable"

COMPATIBILITY_STATUSES: tuple[str, ...] = (
    COMPATIBLE,
    COMPATIBLE_WITH_EXPLICIT_ADAPTER,
    REQUIRES_ROBOT_MODEL_CHANGE,
    REQUIRES_UNSUPPORTED_OBSERVATIONS,
    REQUIRES_UNSUPPORTED_ACTUATOR_SEMANTICS,
    INSUFFICIENT_METADATA,
    UNVERIFIED_TRAINING_BACKEND,
    ARTIFACT_UNAVAILABLE,
)

PROVENANCE_SYNTHETIC = "synthetic_adapter_fixture"
PROVENANCE_EXTERNAL = "externally_sourced_documented"
PROVENANCE_VERIFIED_ISAAC_LAB_PHYSX = "verified_isaac_lab_physx"
PROVENANCE_UNVERIFIED = "unverified"


def canonical_json(payload: Any) -> str:
    """Canonical deterministic JSON used for adapter fingerprints."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_sha256(value: str, *, allow_empty: bool = False) -> str:
    text = str(value).strip().lower()
    if not text and allow_empty:
        return ""
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError("SHA-256 must be a 64-character hexadecimal digest")
    return text


def _length_one_or(value: float | Sequence[float], dim: int) -> tuple[float, ...]:
    if isinstance(value, (int, float)):
        return (float(value),) * dim
    values = tuple(float(item) for item in value)
    if len(values) == 1:
        return values * dim
    return values


class PolicyIdentitySpec(BaseModel):
    """Identity, provenance, and training-backend evidence for a policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: str = Field(min_length=1)
    policy_source: str = Field(min_length=1)
    policy_provenance: Literal[
        "synthetic_adapter_fixture",
        "externally_sourced_documented",
        "verified_isaac_lab_physx",
        "unverified",
    ]
    training_framework: str = Field(min_length=1)
    training_framework_version: str = ""
    training_backend: Literal[
        "physx", "mujoco_warp", "mujoco", "none", "unknown"
    ]
    training_task: str = Field(min_length=1)
    training_seed: int | None = Field(default=None, ge=0)
    source_revision: str = Field(min_length=1)
    onnx_sha256: str
    source_artifact_sha256: str = ""
    license: str = Field(min_length=1)
    adapter_schema_version: str = ADAPTER_SCHEMA_VERSION
    notes: str = ""

    @field_validator("onnx_sha256")
    @classmethod
    def _validate_onnx_sha256(cls, value: str) -> str:
        return _validate_sha256(value)

    @field_validator("source_artifact_sha256")
    @classmethod
    def _validate_source_artifact_sha256(cls, value: str) -> str:
        return _validate_sha256(value, allow_empty=True)

    @model_validator(mode="after")
    def _validate_provenance_consistency(self) -> Self:
        provenance = self.policy_provenance
        if provenance == PROVENANCE_SYNTHETIC:
            if self.training_backend != "none":
                raise ValueError(
                    "synthetic_adapter_fixture must declare training_backend='none'"
                )
            if self.training_framework.strip().lower() != "synthetic":
                raise ValueError(
                    "synthetic_adapter_fixture must declare "
                    "training_framework='synthetic'"
                )
            if not self.training_task.startswith("synthetic_"):
                raise ValueError(
                    "synthetic_adapter_fixture training_task must start with "
                    "'synthetic_'"
                )
            if self.source_revision.strip().lower() != "synthetic":
                raise ValueError(
                    "synthetic_adapter_fixture source_revision must be 'synthetic'"
                )
        elif provenance == PROVENANCE_VERIFIED_ISAAC_LAB_PHYSX:
            if self.training_backend != "physx":
                raise ValueError(
                    "verified_isaac_lab_physx requires training_backend='physx'"
                )
            framework = self.training_framework.strip().lower()
            if "isaac" not in framework or "lab" not in framework:
                raise ValueError(
                    "verified_isaac_lab_physx requires an Isaac Lab "
                    "training_framework"
                )
            if self.source_revision.strip().lower() == "synthetic":
                raise ValueError(
                    "verified_isaac_lab_physx cannot use synthetic provenance"
                )
        elif provenance == PROVENANCE_EXTERNAL:
            if self.training_backend == "none":
                raise ValueError(
                    "externally_sourced_documented requires a real training backend"
                )
        elif provenance == PROVENANCE_UNVERIFIED:
            if self.training_backend == "physx":
                # An unverified artifact may claim a PhysX backend, but the
                # provenance field prevents that claim from being treated as
                # verified transfer evidence.
                pass
        return self

    @property
    def provenance_level(self) -> str:
        return self.policy_provenance


class JointContractSpec(BaseModel):
    """Source joint roster and the source-to-target name mapping.

    ``source_joint_names`` is the complete roster used by the source deployment
    contract. ``target_joint_names[i]`` is the target canonical joint that
    source joint ``i`` maps to. A subset policy may leave some target joints
    uncontrolled, but it may not contain source joints that have no target
    counterpart.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_robot_model: str = Field(min_length=1)
    target_robot_model: str = Field(min_length=1)
    source_joint_names: tuple[str, ...]
    target_joint_names: tuple[str, ...]
    action_joint_names: tuple[str, ...] = ()
    observation_joint_names: tuple[str, ...]
    joint_aliases: dict[str, str] = Field(default_factory=dict)
    joint_signs: dict[str, float] = Field(default_factory=dict)
    joint_position_offsets: dict[str, float] = Field(default_factory=dict)
    source_q_default: tuple[float, ...]
    source_kp: tuple[float, ...]
    source_kd: tuple[float, ...]
    source_tau_limit: tuple[float, ...]
    source_action_scale: tuple[float, ...]
    source_position_limits: tuple[tuple[float, float], ...] | None = None
    source_velocity_limits: tuple[float, ...] | None = None
    uncontrolled_target_joint_behavior: Literal["hold_default", "unsupported"] = (
        "hold_default"
    )
    notes: str = ""

    @field_validator("source_joint_names", "observation_joint_names")
    @classmethod
    def _validate_unique_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("joint name lists must not be empty")
        if len(set(value)) != len(value):
            raise ValueError("joint names must be unique")
        if any(not name for name in value):
            raise ValueError("joint names must be non-empty")
        return value

    @model_validator(mode="after")
    def _validate_mapping(self) -> Self:
        if len(self.target_joint_names) != len(self.source_joint_names):
            raise ValueError(
                "target_joint_names must have one entry per source joint"
            )
        nonempty_targets = [
            name for name in self.target_joint_names if name
        ]
        if len(set(nonempty_targets)) != len(nonempty_targets):
            raise ValueError("target_joint_names must be unique")
        if not self.action_joint_names:
            object.__setattr__(
                self, "action_joint_names", self.source_joint_names
            )
        if len(set(self.action_joint_names)) != len(self.action_joint_names):
            raise ValueError("action_joint_names must be unique")
        unknown_actions = set(self.action_joint_names) - set(self.source_joint_names)
        if unknown_actions:
            raise ValueError(
                f"action joints are not in the source roster: {sorted(unknown_actions)}"
            )
        unknown_observation = set(self.observation_joint_names) - set(
            self.source_joint_names
        )
        if unknown_observation:
            raise ValueError(
                "observation joints are not in the source roster: "
                f"{sorted(unknown_observation)}"
            )
        roster = tuple(self.source_joint_names)
        for field_name in (
            "source_q_default",
            "source_kp",
            "source_kd",
            "source_tau_limit",
            "source_action_scale",
        ):
            values = getattr(self, field_name)
            if len(values) != len(roster):
                raise ValueError(
                    f"{field_name} must have {len(roster)} entries, got {len(values)}"
                )
            if not np.all(np.isfinite(np.asarray(values, dtype=np.float64))):
                raise ValueError(f"{field_name} contains non-finite values")
        for index, (kp, kd, tau, scale) in enumerate(
            zip(
                self.source_kp,
                self.source_kd,
                self.source_tau_limit,
                self.source_action_scale,
            )
        ):
            if kp <= 0.0 or kd <= 0.0 or tau <= 0.0:
                raise ValueError(
                    f"source actuator gains/limits must be positive at index {index}"
                )
            if scale <= 0.0 or not math.isfinite(scale):
                raise ValueError(
                    f"source action scale must be finite and positive at index {index}"
                )
        if self.source_position_limits is not None:
            if len(self.source_position_limits) != len(roster):
                raise ValueError(
                    "source_position_limits must have one pair per source joint"
                )
            for low, high in self.source_position_limits:
                if not math.isfinite(low) or not math.isfinite(high) or low > high:
                    raise ValueError("source position limits must be finite low<=high")
        if self.source_velocity_limits is not None:
            if len(self.source_velocity_limits) != len(roster):
                raise ValueError(
                    "source_velocity_limits must have one entry per source joint"
                )
            if any(
                (not math.isfinite(value)) or value <= 0.0
                for value in self.source_velocity_limits
            ):
                raise ValueError(
                    "source velocity limits must be finite and positive"
                )
        for source, alias in self.joint_aliases.items():
            if source not in roster:
                raise ValueError(f"joint alias key {source!r} is not in the roster")
            if not alias:
                raise ValueError(f"joint alias for {source!r} must be non-empty")
            primary = self.target_joint_names[roster.index(source)]
            if primary and primary != alias:
                raise ValueError(
                    f"joint alias for {source!r} contradicts its explicit "
                    f"target_joint_names entry {primary!r}"
                )
        resolved = [
            self.target_joint_names[index]
            or self.joint_aliases.get(name, "")
            for index, name in enumerate(self.source_joint_names)
        ]
        nonempty_resolved = [name for name in resolved if name]
        if len(set(nonempty_resolved)) != len(nonempty_resolved):
            raise ValueError("joint aliases resolve to ambiguous target joints")
        for name in tuple(self.joint_signs) + tuple(self.joint_position_offsets):
            if name not in roster:
                raise ValueError(f"joint convention key {name!r} is not in the roster")
        for name, sign in self.joint_signs.items():
            if sign not in (-1.0, 1.0):
                raise ValueError(f"joint sign for {name!r} must be +1 or -1")
        for name, offset in self.joint_position_offsets.items():
            if not math.isfinite(float(offset)):
                raise ValueError(f"joint offset for {name!r} must be finite")
        return self

    @property
    def action_dim(self) -> int:
        return len(self.action_joint_names)

    def source_index(self, name: str) -> int:
        return self.source_joint_names.index(name)

    def resolved_target_name(self, source_name: str) -> str:
        index = self.source_joint_names.index(source_name)
        primary = self.target_joint_names[index]
        if primary:
            return primary
        return self.joint_aliases.get(source_name, "")

    def source_q_default_for_actions(self) -> np.ndarray:
        return np.asarray(
            [
                self.source_q_default[self.source_index(name)]
                for name in self.action_joint_names
            ],
            dtype=np.float64,
        )

    def source_action_scale_for_actions(self) -> np.ndarray:
        return np.asarray(
            [
                self.source_action_scale[self.source_index(name)]
                for name in self.action_joint_names
            ],
            dtype=np.float64,
        )


class ObservationTermSpec(BaseModel):
    """One source observation term in concatenation order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Literal[
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "velocity_command",
        "joint_pos_rel",
        "joint_vel_rel",
        "prev_action",
        "quaternion",
        "gait_phase",
    ]
    dim: PositiveInt
    frame: Literal["body", "world", "command", "joint", "gait_clock"]
    units: str = Field(min_length=1)
    scale: float | tuple[float, ...] = 1.0
    offset: float | tuple[float, ...] = 0.0
    clip: tuple[float, float] | None = None
    scale_first: bool = False
    normalization: Literal["none", "embedded_in_onnx", "external"] = "none"
    history_length: PositiveInt = 1
    history_initialization: Literal["repeat_first", "zeros"] = "repeat_first"
    quaternion_convention: Literal["wxyz", "xyzw"] | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_term(self) -> Self:
        expected = SUPPORTED_TERM_DIMS[self.name]
        if expected is not None and self.dim != expected:
            raise ValueError(
                f"observation term {self.name!r} must have dim {expected}, "
                f"got {self.dim}"
            )
        expected_frame = {
            "base_lin_vel": "body",
            "base_ang_vel": "body",
            "projected_gravity": "body",
            "quaternion": "body",
            "velocity_command": "command",
            "joint_pos_rel": "joint",
            "joint_vel_rel": "joint",
            "prev_action": "joint",
            "gait_phase": "gait_clock",
        }[self.name]
        if self.frame != expected_frame:
            raise ValueError(
                f"observation term {self.name!r} must use frame "
                f"{expected_frame!r}, got {self.frame!r}"
            )
        scale = _length_one_or(self.scale, self.dim)
        if len(scale) != self.dim:
            raise ValueError(
                f"{self.name} scale must be scalar or have {self.dim} entries"
            )
        if any((not math.isfinite(value)) or value <= 0.0 for value in scale):
            raise ValueError(f"{self.name} scale must be finite and positive")
        offset = _length_one_or(self.offset, self.dim)
        if len(offset) != self.dim or not all(
            math.isfinite(value) for value in offset
        ):
            raise ValueError(
                f"{self.name} offset must be finite scalar or length {self.dim}"
            )
        if self.clip is not None:
            low, high = float(self.clip[0]), float(self.clip[1])
            if not math.isfinite(low) or not math.isfinite(high) or low > high:
                raise ValueError(f"{self.name} clip must be finite low<=high")
        if self.name == "quaternion":
            if self.quaternion_convention is None:
                raise ValueError("quaternion term requires quaternion_convention")
        elif self.quaternion_convention is not None:
            raise ValueError(
                f"{self.name} must not declare quaternion_convention"
            )
        if self.name == "gait_phase":
            period = self.parameters.get("period_sec")
            if period is None:
                raise ValueError("gait_phase requires parameters.period_sec")
            period_value = float(period)
            if not math.isfinite(period_value) or period_value <= 0.0:
                raise ValueError("gait_phase period_sec must be finite and positive")
        return self

    def scale_vector(self) -> np.ndarray:
        return np.asarray(_length_one_or(self.scale, self.dim), dtype=np.float64)

    def offset_vector(self) -> np.ndarray:
        return np.asarray(_length_one_or(self.offset, self.dim), dtype=np.float64)


class ObservationContractSpec(BaseModel):
    """Ordered source observation terms plus group-level history layout."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    terms: tuple[ObservationTermSpec, ...]
    history_layout: Literal["term_major", "frame_major"] = "term_major"
    notes: str = ""

    @model_validator(mode="after")
    def _validate_terms(self) -> Self:
        if not self.terms:
            raise ValueError("observation contract must contain at least one term")
        names = [term.name for term in self.terms]
        if len(set(names)) != len(names):
            raise ValueError("observation term names must be unique")
        if self.history_layout == "frame_major":
            lengths = {term.history_length for term in self.terms}
            if len(lengths) != 1:
                raise ValueError(
                    "frame_major history requires all terms to have the same "
                    "history_length"
                )
        return self

    @property
    def term_names(self) -> tuple[str, ...]:
        return tuple(term.name for term in self.terms)

    @property
    def observation_dim(self) -> int:
        return int(
            sum(term.dim * term.history_length for term in self.terms)
        )

    @property
    def history_required(self) -> bool:
        return any(term.history_length > 1 for term in self.terms)

    @property
    def max_history_length(self) -> int:
        return max(term.history_length for term in self.terms)

    def term(self, name: str) -> ObservationTermSpec:
        for term in self.terms:
            if term.name == name:
                return term
        raise KeyError(f"observation term {name!r} is not declared")


class ActionContractSpec(BaseModel):
    """Source action semantics and optional output clipping."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    semantics: Literal["position_target", "velocity_target", "torque"]
    action_dim: PositiveInt
    clip: tuple[float, float] | None = None
    clip_before_prev_action: bool = True
    notes: str = ""

    @model_validator(mode="after")
    def _validate_action(self) -> Self:
        if self.clip is not None:
            low, high = float(self.clip[0]), float(self.clip[1])
            if not math.isfinite(low) or not math.isfinite(high) or low > high:
                raise ValueError("action clip must be finite low<=high")
        return self


class FrameTransformSpec(BaseModel):
    """Optional constant target-body -> source-body frame transform."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_to_source_rotation: tuple[tuple[float, float, float], ...] | None = None
    target_to_source_quaternion_wxyz: tuple[float, float, float, float] | None = (
        None
    )
    notes: str = ""

    @model_validator(mode="after")
    def _validate_transform(self) -> Self:
        if self.target_to_source_rotation is None:
            if self.target_to_source_quaternion_wxyz is not None:
                raise ValueError(
                    "quaternion frame transform requires the rotation matrix"
                )
            return self
        matrix = np.asarray(self.target_to_source_rotation, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError("target_to_source_rotation must be 3x3")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("target_to_source_rotation contains non-finite values")
        if not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-9):
            raise ValueError("target_to_source_rotation must be orthonormal")
        if not math.isclose(float(np.linalg.det(matrix)), 1.0, abs_tol=1e-9):
            raise ValueError("target_to_source_rotation must have determinant +1")
        if self.target_to_source_quaternion_wxyz is not None:
            quat = np.asarray(
                self.target_to_source_quaternion_wxyz, dtype=np.float64
            )
            if np.linalg.norm(quat) < 1e-12:
                raise ValueError("frame quaternion must have non-zero norm")
            from .mapping import quat_wxyz_to_matrix

            quat = quat / np.linalg.norm(quat)
            if not np.allclose(
                quat_wxyz_to_matrix(quat), matrix, atol=1e-9
            ):
                raise ValueError(
                    "frame quaternion is inconsistent with target_to_source_rotation"
                )
        return self

    @property
    def is_identity(self) -> bool:
        return self.target_to_source_rotation is None


class InferenceContractSpec(BaseModel):
    """ONNX signature and source inference timing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_names: tuple[str, ...]
    input_shapes: tuple[tuple[int, ...], ...]
    input_dtypes: tuple[str, ...] = ("float32",)
    output_names: tuple[str, ...]
    output_shapes: tuple[tuple[int, ...], ...]
    output_dtypes: tuple[str, ...] = ("float32",)
    normalization_embedded: bool
    architecture: Literal["feed_forward", "history", "recurrent"]
    recurrent_hidden_state_input: str | None = None
    recurrent_hidden_state_output: str | None = None
    control_hz: PositiveFloat
    quaternion_convention: Literal["wxyz", "xyzw"] = "wxyz"
    frame_transform: FrameTransformSpec = Field(default_factory=FrameTransformSpec)
    notes: str = ""

    @model_validator(mode="after")
    def _validate_inference(self) -> Self:
        if not self.input_names or len(self.input_names) != len(self.input_shapes):
            raise ValueError("input_names and input_shapes must align")
        if not self.output_names or len(self.output_names) != len(self.output_shapes):
            raise ValueError("output_names and output_shapes must align")
        if len(self.input_dtypes) != len(self.input_names):
            raise ValueError("input_dtypes must align with input_names")
        if len(self.output_dtypes) != len(self.output_names):
            raise ValueError("output_dtypes must align with output_names")
        if len(set(self.input_names)) != len(self.input_names):
            raise ValueError("ONNX input names must be unique")
        if len(set(self.output_names)) != len(self.output_names):
            raise ValueError("ONNX output names must be unique")
        for shape in self.input_shapes + self.output_shapes:
            if not shape:
                raise ValueError("ONNX shapes must not be empty")
            for dim in shape:
                if dim == 0 or dim < -1:
                    raise ValueError("ONNX shape dims must be positive or -1")
        supported_dtypes = {"float32", "float64"}
        for dtype in self.input_dtypes + self.output_dtypes:
            if dtype not in supported_dtypes:
                raise ValueError(f"unsupported ONNX dtype {dtype!r}")
        if self.input_shapes[0][0] not in (1, -1):
            raise ValueError(
                "the primary ONNX input batch dimension must be 1 or -1"
            )
        if self.output_shapes[0][0] not in (1, -1):
            raise ValueError(
                "the primary ONNX output batch dimension must be 1 or -1"
            )
        if self.architecture == "recurrent":
            if (
                self.recurrent_hidden_state_input is None
                or self.recurrent_hidden_state_output is None
            ):
                raise ValueError(
                    "recurrent architecture requires hidden-state input/output names"
                )
        elif (
            self.recurrent_hidden_state_input is not None
            or self.recurrent_hidden_state_output is not None
        ):
            raise ValueError(
                "hidden-state names are only valid for recurrent architecture"
            )
        return self

    @property
    def primary_input_name(self) -> str:
        return self.input_names[0]

    @property
    def primary_output_name(self) -> str:
        return self.output_names[0]


class ActuatorContractSpec(BaseModel):
    """How source PD/actuator differences are treated during translation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    translation: Literal["strict", "report_difference"] = "strict"
    kp_relative_tolerance: FiniteFloat = Field(default=1e-6, gt=0.0)
    kd_relative_tolerance: FiniteFloat = Field(default=1e-6, gt=0.0)
    tau_limit_relative_tolerance: FiniteFloat = Field(default=1e-6, gt=0.0)
    notes: str = ""


class ExternalPolicyContract(BaseModel):
    """Complete validated deployment contract for one external policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter_schema_version: str = ADAPTER_SCHEMA_VERSION
    identity: PolicyIdentitySpec
    robot: JointContractSpec
    observations: ObservationContractSpec
    action: ActionContractSpec
    inference: InferenceContractSpec
    actuators: ActuatorContractSpec = Field(default_factory=ActuatorContractSpec)
    notes: str = ""

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> Self:
        if self.adapter_schema_version != ADAPTER_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported adapter_schema_version "
                f"{self.adapter_schema_version!r}; expected {ADAPTER_SCHEMA_VERSION}"
            )
        if self.identity.adapter_schema_version != self.adapter_schema_version:
            raise ValueError(
                "identity.adapter_schema_version must match the top-level version"
            )
        if self.action.action_dim != self.robot.action_dim:
            raise ValueError(
                f"action_dim {self.action.action_dim} does not match the "
                f"action joint count {self.robot.action_dim}"
            )
        if self.observations.observation_dim != self.inference.input_shapes[0][-1]:
            raise ValueError(
                "declared observation dimension does not match the primary ONNX "
                "input trailing dimension"
            )
        if self.action.action_dim != self.inference.output_shapes[0][-1]:
            raise ValueError(
                "declared action dimension does not match the primary ONNX "
                "output trailing dimension"
            )
        for term in self.observations.terms:
            if term.name == "joint_pos_rel" and term.dim != len(
                self.robot.observation_joint_names
            ):
                raise ValueError(
                    "joint_pos_rel dim must equal the observation joint count"
                )
            if term.name == "joint_vel_rel" and term.dim != len(
                self.robot.observation_joint_names
            ):
                raise ValueError(
                    "joint_vel_rel dim must equal the observation joint count"
                )
            if term.name == "prev_action" and term.dim != self.action.action_dim:
                raise ValueError(
                    "prev_action dim must equal the action dimension"
                )
        return self

    @property
    def observation_dim(self) -> int:
        return self.observations.observation_dim

    @property
    def action_dim(self) -> int:
        return self.action.action_dim

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def digest(self) -> str:
        return canonical_sha256(self.to_dict())

    def metadata_record(self) -> dict[str, Any]:
        """Flat metadata suitable for results, registry, and cache identity."""
        return {
            "policy_id": self.identity.policy_id,
            "policy_source": self.identity.policy_source,
            "policy_provenance": self.identity.policy_provenance,
            "training_framework": self.identity.training_framework,
            "training_framework_version": self.identity.training_framework_version,
            "training_backend": self.identity.training_backend,
            "training_task": self.identity.training_task,
            "training_seed": self.identity.training_seed,
            "source_revision": self.identity.source_revision,
            "onnx_sha256": self.identity.onnx_sha256,
            "source_artifact_sha256": self.identity.source_artifact_sha256,
            "license": self.identity.license,
            "adapter_schema_version": self.adapter_schema_version,
            "source_robot_model": self.robot.source_robot_model,
            "target_robot_model": self.robot.target_robot_model,
            "action_joint_names": list(self.robot.action_joint_names),
            "observation_joint_names": list(self.robot.observation_joint_names),
            "observation_terms": list(self.observations.term_names),
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "action_semantics": self.action.semantics,
            "control_hz": float(self.inference.control_hz),
            "architecture": self.inference.architecture,
            "history_required": self.observations.history_required,
            "history_layout": self.observations.history_layout,
            "normalization_embedded": self.inference.normalization_embedded,
            "source_q_default": list(self.robot.source_q_default),
            "source_kp": list(self.robot.source_kp),
            "source_kd": list(self.robot.source_kd),
            "source_tau_limit": list(self.robot.source_tau_limit),
            "source_action_scale": list(self.robot.source_action_scale),
            "uncontrolled_target_joint_behavior": (
                self.robot.uncontrolled_target_joint_behavior
            ),
            "contract_sha256": self.digest(),
        }


def load_external_contract(path: str | Path) -> ExternalPolicyContract:
    """Load and validate an external-policy YAML contract."""
    contract_path = Path(path).expanduser()
    if not contract_path.is_file():
        raise FileNotFoundError(f"external policy contract not found: {contract_path}")
    with contract_path.open("r", encoding="utf-8") as stream:
        payload: Any = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError(
            f"external policy contract {contract_path} must contain a YAML mapping"
        )
    try:
        return ExternalPolicyContract.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(
            f"invalid external policy contract {contract_path}: {exc}"
        ) from exc


def load_external_contract_payload(
    payload: Mapping[str, Any],
) -> ExternalPolicyContract:
    try:
        return ExternalPolicyContract.model_validate(dict(payload))
    except ValidationError as exc:
        raise ValueError(f"invalid external policy contract: {exc}") from exc


@dataclass(slots=True)
class OnnxSignature:
    """Minimal inspected ONNX signature."""

    input_names: tuple[str, ...]
    input_shapes: tuple[tuple[int | str | None, ...], ...]
    input_dtypes: tuple[str, ...]
    output_names: tuple[str, ...]
    output_shapes: tuple[tuple[int | str | None, ...], ...]
    output_dtypes: tuple[str, ...]
    opset: int
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        def shapes(values: tuple[tuple[int | str | None, ...], ...]) -> list[list[Any]]:
            return [list(shape) for shape in values]

        return {
            "input_names": list(self.input_names),
            "input_shapes": shapes(self.input_shapes),
            "input_dtypes": list(self.input_dtypes),
            "output_names": list(self.output_names),
            "output_shapes": shapes(self.output_shapes),
            "output_dtypes": list(self.output_dtypes),
            "opset": self.opset,
            "size_bytes": self.size_bytes,
        }


_DTYPE_NAMES = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    8: "string",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
}


def inspect_onnx_artifact(path: str | Path) -> OnnxSignature:
    """Read the ONNX graph signature without executing the model."""
    import onnx

    onnx_path = Path(path).expanduser()
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX artifact not found: {onnx_path}")
    model = onnx.load(str(onnx_path))
    opset = max(
        (int(item.version) for item in model.opset_import if item.domain in ("", "ai.onnx")),
        default=0,
    )

    def shape_of(value_info: Any) -> tuple[int | str | None, ...]:
        tensor_type = value_info.type.tensor_type
        dims: list[int | str | None] = []
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(int(dim.dim_value))
            elif dim.HasField("dim_param"):
                dims.append(str(dim.dim_param))
            else:
                dims.append(None)
        return tuple(dims)

    def dtype_of(value_info: Any) -> str:
        return _DTYPE_NAMES.get(
            int(value_info.type.tensor_type.elem_type), "unknown"
        )

    return OnnxSignature(
        input_names=tuple(item.name for item in model.graph.input),
        input_shapes=tuple(shape_of(item) for item in model.graph.input),
        input_dtypes=tuple(dtype_of(item) for item in model.graph.input),
        output_names=tuple(item.name for item in model.graph.output),
        output_shapes=tuple(shape_of(item) for item in model.graph.output),
        output_dtypes=tuple(dtype_of(item) for item in model.graph.output),
        opset=int(opset),
        size_bytes=int(onnx_path.stat().st_size),
    )


def _shape_matches(
    declared: Sequence[int], actual: Sequence[int | str | None]
) -> bool:
    if len(declared) != len(actual):
        return False
    for expected, observed in zip(declared, actual):
        if expected == -1 or observed in (None, -1):
            continue
        if isinstance(observed, str):
            continue
        if int(observed) != int(expected):
            return False
    return True


def validate_onnx_signature(
    signature: OnnxSignature, contract: ExternalPolicyContract
) -> list[str]:
    """Validate an inspected ONNX signature against a policy contract.

    Raises ``ValueError`` on a hard mismatch and returns non-fatal notes.
    """
    notes: list[str] = []
    inference = contract.inference
    if signature.input_names != inference.input_names:
        raise ValueError(
            f"ONNX input names {signature.input_names} do not match contract "
            f"{inference.input_names}"
        )
    if signature.output_names != inference.output_names:
        raise ValueError(
            f"ONNX output names {signature.output_names} do not match contract "
            f"{inference.output_names}"
        )
    for index, (declared, actual) in enumerate(
        zip(inference.input_shapes, signature.input_shapes)
    ):
        if not _shape_matches(declared, actual):
            raise ValueError(
                f"ONNX input {index} shape {actual} does not match declared "
                f"{declared}"
            )
    for index, (declared, actual) in enumerate(
        zip(inference.output_shapes, signature.output_shapes)
    ):
        if not _shape_matches(declared, actual):
            raise ValueError(
                f"ONNX output {index} shape {actual} does not match declared "
                f"{declared}"
            )
    if signature.input_dtypes != inference.input_dtypes:
        raise ValueError(
            f"ONNX input dtypes {signature.input_dtypes} do not match "
            f"{inference.input_dtypes}"
        )
    if signature.output_dtypes != inference.output_dtypes:
        raise ValueError(
            f"ONNX output dtypes {signature.output_dtypes} do not match "
            f"{inference.output_dtypes}"
        )
    if not inference.normalization_embedded:
        notes.append(
            "contract declares that observation normalization is not embedded in "
            "the ONNX graph; external normalization is not implemented"
        )
    return notes


@dataclass(slots=True)
class CompatibilityReport:
    """Outcome of comparing an external contract with the target contract."""

    status: str
    reasons: list[str]
    warnings: list[str]
    mapped_source_joints: int
    source_only_joints: tuple[str, ...]
    target_only_joints: tuple[str, ...]
    kp_differences: dict[str, float] = field(default_factory=dict)
    kd_differences: dict[str, float] = field(default_factory=dict)
    tau_limit_differences: dict[str, float] = field(default_factory=dict)
    control_period_ok: bool = True
    action_semantics_supported: bool = True
    observations_supported: bool = True
    recurrent_supported: bool = True
    provenance_verified: bool = True

    @property
    def is_executable(self) -> bool:
        return self.status in (
            COMPATIBLE,
            COMPATIBLE_WITH_EXPLICIT_ADAPTER,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "is_executable": self.is_executable,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
            "mapped_source_joints": self.mapped_source_joints,
            "source_only_joints": list(self.source_only_joints),
            "target_only_joints": list(self.target_only_joints),
            "kp_differences": dict(self.kp_differences),
            "kd_differences": dict(self.kd_differences),
            "tau_limit_differences": dict(self.tau_limit_differences),
            "control_period_ok": self.control_period_ok,
            "action_semantics_supported": self.action_semantics_supported,
            "observations_supported": self.observations_supported,
            "recurrent_supported": self.recurrent_supported,
            "provenance_verified": self.provenance_verified,
        }


def _relative_difference(source: float, target: float) -> float:
    denominator = max(abs(float(target)), 1e-12)
    return abs(float(source) - float(target)) / denominator


def classify_compatibility(
    contract: ExternalPolicyContract,
    target_contract: G1Contract,
) -> CompatibilityReport:
    """Compare an external contract with the canonical target contract.

    The returned status is one of :data:`COMPATIBILITY_STATUSES`. Structural
    metadata errors (duplicate names, missing fields, unknown terms) are
    rejected earlier by Pydantic and are reported by the CLI as
    ``insufficient_metadata``.
    """
    reasons: list[str] = []
    warnings: list[str] = []
    target_names = set(target_contract.joint_names)
    robot = contract.robot

    if robot.target_robot_model != target_contract.model_name:
        reasons.append(
            f"target robot model {robot.target_robot_model!r} does not match "
            f"{target_contract.model_name!r}"
        )

    mapped_target_names = {
        robot.resolved_target_name(source)
        for source in robot.source_joint_names
        if robot.resolved_target_name(source)
    }
    unknown_target = sorted(
        name for name in mapped_target_names if name not in target_names
    )
    source_only = tuple(
        sorted(
            source
            for source in robot.source_joint_names
            if robot.resolved_target_name(source) not in target_names
        )
    )
    missing_target = tuple(
        sorted(target_names - mapped_target_names)
    )

    if unknown_target:
        reasons.append(
            "source joints resolve to target joints that do not exist: "
            + ", ".join(unknown_target)
        )
    if source_only:
        reasons.append(
            "source-only joints have no target counterpart (robot-model change "
            "required): " + ", ".join(source_only)
        )
    if missing_target:
        if robot.uncontrolled_target_joint_behavior == "hold_default":
            warnings.append(
                "target joints not controlled by the source policy are held at "
                "the target default by canonical action 0: "
                + ", ".join(missing_target)
            )
        else:
            reasons.append(
                "target joints have no source behavior: " + ", ".join(missing_target)
            )

    control_period_ok = math.isclose(
        float(contract.inference.control_hz),
        float(target_contract.control_hz),
        rel_tol=1e-9,
    )
    if not control_period_ok:
        reasons.append(
            f"source control rate {contract.inference.control_hz} Hz does not "
            f"match target {target_contract.control_hz} Hz"
        )

    action_semantics_supported = contract.action.semantics == "position_target"
    if not action_semantics_supported:
        reasons.append(
            f"action semantics {contract.action.semantics!r} are not translatable "
            "to the target position-target PD actuator"
        )

    observations_supported = True
    for term in contract.observations.terms:
        if term.name not in SUPPORTED_OBSERVATION_TERMS:
            observations_supported = False
            reasons.append(f"unsupported observation term {term.name!r}")
        if term.normalization == "external":
            observations_supported = False
            reasons.append(
                f"observation term {term.name!r} uses external normalization, "
                "which is not implemented"
            )
        if term.name in ("joint_pos_rel", "joint_vel_rel"):
            missing = set(robot.observation_joint_names) - target_names
            if missing:
                observations_supported = False
                reasons.append(
                    f"{term.name} includes joints absent from the target: "
                    + ", ".join(sorted(missing))
                )
    if contract.action.semantics == "position_target":
        for name in robot.action_joint_names:
            if robot.resolved_target_name(name) not in target_names:
                observations_supported = False

    recurrent_supported = contract.inference.architecture != "recurrent"
    if not recurrent_supported:
        reasons.append(
            "recurrent policy hidden state is not supported by this adapter"
        )

    # Actuator comparison is per mapped joint, in source roster order.
    kp_diff: dict[str, float] = {}
    kd_diff: dict[str, float] = {}
    tau_diff: dict[str, float] = {}
    target_joint_map = {
        joint.name: joint for joint in target_contract.joints
    }
    for index, source_name in enumerate(robot.source_joint_names):
        target_name = robot.resolved_target_name(source_name)
        target_joint = target_joint_map.get(target_name)
        if target_joint is None:
            continue
        kp_diff[source_name] = _relative_difference(
            robot.source_kp[index], target_joint.kp
        )
        kd_diff[source_name] = _relative_difference(
            robot.source_kd[index], target_joint.kd
        )
        tau_diff[source_name] = _relative_difference(
            robot.source_tau_limit[index], target_joint.tau_limit
        )
    material_gain_mismatch = any(
        value > contract.actuators.kp_relative_tolerance
        for value in kp_diff.values()
    ) or any(
        value > contract.actuators.kd_relative_tolerance
        for value in kd_diff.values()
    )
    material_tau_mismatch = any(
        value > contract.actuators.tau_limit_relative_tolerance
        for value in tau_diff.values()
    )
    if material_gain_mismatch or material_tau_mismatch:
        if contract.actuators.translation == "strict":
            reasons.append(
                "source PD gains or torque limits differ materially from the "
                "target contract; set actuators.translation='report_difference' "
                "to run with an explicit, reported actuator mismatch"
            )
        else:
            warnings.append(
                "source PD gains or torque limits differ materially from the "
                "target contract; results use the target PD law and are not a "
                "bitwise reproduction of source deployment"
            )

    provenance_verified = contract.identity.policy_provenance != PROVENANCE_UNVERIFIED
    if not provenance_verified:
        reasons.append(
            "policy provenance is unverified; adapter execution is blocked "
            "unless explicitly allowed"
        )

    # Mapping scale/default differences are supported but make the adapter
    # explicit rather than transparent.
    identity_mapping = all(
        robot.resolved_target_name(source) == source
        for source in robot.source_joint_names
    )
    identity_defaults = all(
        math.isclose(
            float(robot.source_q_default[index]),
            float(target_contract.q_default[target_contract.joint_names.index(
                robot.resolved_target_name(source)
            )]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for index, source in enumerate(robot.source_joint_names)
        if robot.resolved_target_name(source) in target_contract.joint_names
    )
    identity_scales = all(
        math.isclose(
            float(robot.source_action_scale[index]),
            float(target_contract.action_scale),
            rel_tol=1e-12,
        )
        for index in range(len(robot.source_joint_names))
    )
    has_aliases = bool(robot.joint_aliases)
    has_signs = any(sign != 1.0 for sign in robot.joint_signs.values())
    has_offsets = any(
        not math.isclose(offset, 0.0, abs_tol=1e-12)
        for offset in robot.joint_position_offsets.values()
    )
    explicit_mapping = (
        not identity_mapping
        or not identity_defaults
        or not identity_scales
        or has_aliases
        or has_signs
        or has_offsets
        or material_gain_mismatch
        or material_tau_mismatch
        or bool(missing_target)
        or contract.observations.history_required
    )
    if explicit_mapping:
        warnings.append(
            "deployment uses an explicit source-to-target mapping; observation, "
            "action, default-pose, gain, or history differences are recorded in "
            "the adapter metadata"
        )

    status = COMPATIBLE
    if reasons:
        if unknown_target or source_only:
            status = REQUIRES_ROBOT_MODEL_CHANGE
        elif not action_semantics_supported or not control_period_ok:
            status = REQUIRES_UNSUPPORTED_ACTUATOR_SEMANTICS
        elif material_gain_mismatch or material_tau_mismatch:
            status = REQUIRES_UNSUPPORTED_ACTUATOR_SEMANTICS
        elif not observations_supported or not recurrent_supported:
            status = REQUIRES_UNSUPPORTED_OBSERVATIONS
        elif not provenance_verified:
            status = UNVERIFIED_TRAINING_BACKEND
        else:
            status = INSUFFICIENT_METADATA
    elif explicit_mapping:
        status = COMPATIBLE_WITH_EXPLICIT_ADAPTER

    return CompatibilityReport(
        status=status,
        reasons=reasons,
        warnings=warnings,
        mapped_source_joints=sum(
            1
            for source in robot.source_joint_names
            if robot.resolved_target_name(source) in target_names
        ),
        source_only_joints=source_only,
        target_only_joints=missing_target,
        kp_differences=kp_diff,
        kd_differences=kd_diff,
        tau_limit_differences=tau_diff,
        control_period_ok=control_period_ok,
        action_semantics_supported=action_semantics_supported,
        observations_supported=observations_supported,
        recurrent_supported=recurrent_supported,
        provenance_verified=provenance_verified,
    )


def build_synthetic_contract(
    *,
    policy_id: str,
    source_joint_names: Sequence[str],
    target_joint_names: Sequence[str],
    target_contract: G1Contract,
    observation_terms: Sequence[ObservationTermSpec],
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    input_name: str = "policy_obs",
    output_name: str = "actions",
    source_q_default: Sequence[float] | None = None,
    source_action_scale: Sequence[float] | None = None,
    source_kp: Sequence[float] | None = None,
    source_kd: Sequence[float] | None = None,
    source_tau_limit: Sequence[float] | None = None,
    history_layout: Literal["term_major", "frame_major"] = "term_major",
    seed: int | None = None,
    onnx_sha256: str = "0" * 64,
) -> ExternalPolicyContract:
    """Build an explicitly synthetic fixture contract.

    This helper deliberately hard-codes ``training_backend='none'`` and
    ``policy_provenance='synthetic_adapter_fixture'``. It is the normal fixture
    generation path, so a synthetic fixture cannot silently receive genuine
    PhysX-trained provenance through it.
    """
    names = tuple(source_joint_names)
    target_names = tuple(target_joint_names)
    if source_q_default is None:
        source_q_default = (0.0,) * len(names)
    if source_action_scale is None:
        source_action_scale = (target_contract.action_scale,) * len(names)
    target_by_name = {joint.name: joint for joint in target_contract.joints}
    if source_kp is None:
        source_kp = tuple(
            target_by_name[target].kp if target in target_by_name else 1.0
            for target in target_names
        )
    if source_kd is None:
        source_kd = tuple(
            target_by_name[target].kd if target in target_by_name else 1.0
            for target in target_names
        )
    if source_tau_limit is None:
        source_tau_limit = tuple(
            target_by_name[target].tau_limit if target in target_by_name else 1.0
            for target in target_names
        )
    return ExternalPolicyContract(
        identity=PolicyIdentitySpec(
            policy_id=policy_id,
            policy_source="synthetic://adapter-fixture",
            policy_provenance=PROVENANCE_SYNTHETIC,
            training_framework="synthetic",
            training_framework_version="0",
            training_backend="none",
            training_task="synthetic_adapter_fixture",
            training_seed=seed,
            source_revision="synthetic",
            onnx_sha256=onnx_sha256,
            source_artifact_sha256="",
            license="synthetic-test-fixture",
            notes="generated by build_synthetic_contract; not a trained policy",
        ),
        robot=JointContractSpec(
            source_robot_model="synthetic_source_robot",
            target_robot_model=target_contract.model_name,
            source_joint_names=names,
            target_joint_names=target_names,
            action_joint_names=names,
            observation_joint_names=names,
            source_q_default=tuple(float(value) for value in source_q_default),
            source_kp=tuple(float(value) for value in source_kp),
            source_kd=tuple(float(value) for value in source_kd),
            source_tau_limit=tuple(float(value) for value in source_tau_limit),
            source_action_scale=tuple(
                float(value) for value in source_action_scale
            ),
        ),
        observations=ObservationContractSpec(
            terms=tuple(observation_terms), history_layout=history_layout
        ),
        action=ActionContractSpec(
            semantics="position_target", action_dim=len(names)
        ),
        inference=InferenceContractSpec(
            input_names=(input_name,),
            input_shapes=(tuple(int(value) for value in input_shape),),
            input_dtypes=("float32",),
            output_names=(output_name,),
            output_shapes=(tuple(int(value) for value in output_shape),),
            output_dtypes=("float32",),
            normalization_embedded=True,
            architecture=(
                "history" if any(t.history_length > 1 for t in observation_terms)
                else "feed_forward"
            ),
            control_hz=target_contract.control_hz,
            quaternion_convention="wxyz",
        ),
    )


__all__ = [
    "ADAPTER_SCHEMA_VERSION",
    "ARTIFACT_UNAVAILABLE",
    "COMPATIBILITY_STATUSES",
    "COMPATIBLE",
    "COMPATIBLE_WITH_EXPLICIT_ADAPTER",
    "CompatibilityReport",
    "ExternalPolicyContract",
    "INSUFFICIENT_METADATA",
    "ObservationContractSpec",
    "ObservationTermSpec",
    "OnnxSignature",
    "PROVENANCE_EXTERNAL",
    "PROVENANCE_SYNTHETIC",
    "PROVENANCE_UNVERIFIED",
    "PROVENANCE_VERIFIED_ISAAC_LAB_PHYSX",
    "REQUIRES_ROBOT_MODEL_CHANGE",
    "REQUIRES_UNSUPPORTED_ACTUATOR_SEMANTICS",
    "REQUIRES_UNSUPPORTED_OBSERVATIONS",
    "SUPPORTED_OBSERVATION_TERMS",
    "UNVERIFIED_TRAINING_BACKEND",
    "build_synthetic_contract",
    "canonical_json",
    "canonical_sha256",
    "classify_compatibility",
    "inspect_onnx_artifact",
    "load_external_contract",
    "load_external_contract_payload",
    "sha256_file",
    "validate_onnx_signature",
]
