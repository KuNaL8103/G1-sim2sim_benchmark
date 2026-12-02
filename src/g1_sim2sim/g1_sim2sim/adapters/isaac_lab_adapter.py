"""Provenance-aware adapter for a genuine external Isaac Lab policy.

The adapter is deliberately strict. It loads an external ONNX artifact together
with a validated :class:`ExternalPolicyContract`, verifies the artifact hash and
graph signature, compares the source deployment contract with the canonical
target contract, reconstructs the source observation, runs deterministic CPU
ONNX inference, and converts the source-native position action into the
canonical target action.

It never edits weights, grants a policy privileged disturbance state, or labels
a synthetic fixture as a trained policy.
"""

from __future__ import annotations

import dataclasses
import hmac
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from numpy.typing import ArrayLike, NDArray

from ..contract import G1Contract, load_contract
from .actions import ActionConversion, SourceActionConverter
from .contract import (
    COMPATIBLE,
    COMPATIBLE_WITH_EXPLICIT_ADAPTER,
    PROVENANCE_EXTERNAL,
    PROVENANCE_SYNTHETIC,
    PROVENANCE_UNVERIFIED,
    PROVENANCE_VERIFIED_ISAAC_LAB_PHYSX,
    CompatibilityReport,
    ExternalPolicyContract,
    canonical_sha256,
    classify_compatibility,
    inspect_onnx_artifact,
    load_external_contract,
    sha256_file,
    validate_onnx_signature,
)
from ..inference.context import PolicyStepContext
from .mapping import JointMapping
from .observations import SourceObservation, SourceObservationBuilder

ADAPTER_IMPLEMENTATION_VERSION = "1.0"
_ADAPTER_DIR = Path(__file__).resolve().parent


@dataclasses.dataclass(slots=True)
class ExternalPolicyMetadataView:
    """Small sidecar-shaped view for legacy provenance readers."""

    policy_id: str
    policy_name: str
    variant_name: str
    seed: int | None
    onnx_sha256: str
    source: str
    engine_origin: str
    obs_dim: int
    action_dim: int
    joint_names: tuple[str, ...]
    notes: str


class IsaacLabPolicyAdapter:
    """Validated external-policy runner with source-native state tracking."""

    #: The lockstep evaluator supplies raw state in addition to the 78-D vector.
    requires_step_context = True

    def __init__(
        self,
        onnx_path: str | Path,
        contract_path: str | Path,
        *,
        target_contract: G1Contract | None = None,
        allow_unverified_provenance: bool = False,
        allow_incompatible: bool = False,
    ) -> None:
        self.onnx_path = Path(onnx_path).expanduser()
        self.contract_path = Path(contract_path).expanduser()
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"external ONNX policy not found: {self.onnx_path}")
        self.external_contract = load_external_contract(self.contract_path)
        self.contract = (
            target_contract if target_contract is not None else load_contract()
        )
        self.target_contract = self.contract

        actual_sha256 = sha256_file(self.onnx_path)
        declared_sha256 = self.external_contract.identity.onnx_sha256
        if not hmac.compare_digest(actual_sha256, declared_sha256):
            raise ValueError(
                "external ONNX SHA-256 does not match the policy contract "
                "(artifact tampered or contract stale)"
            )
        self.onnx_sha256 = actual_sha256

        self.signature = inspect_onnx_artifact(self.onnx_path)
        self.signature_notes = validate_onnx_signature(
            self.signature, self.external_contract
        )
        self.compatibility: CompatibilityReport = classify_compatibility(
            self.external_contract, self.contract
        )
        if not self.compatibility.is_executable and not allow_incompatible:
            raise ValueError(
                "external policy is not executable against the target contract: "
                f"status={self.compatibility.status}; "
                + "; ".join(self.compatibility.reasons)
            )
        provenance = self.external_contract.identity.policy_provenance
        if provenance == PROVENANCE_UNVERIFIED and not allow_unverified_provenance:
            raise ValueError(
                "external policy provenance is unverified; refusing execution "
                "without allow_unverified_provenance=True"
            )
        if (
            self.external_contract.inference.architecture == "recurrent"
            and not allow_incompatible
        ):
            raise ValueError(
                "recurrent external policies are not supported by this adapter"
            )

        self.mapping = JointMapping.from_contract(
            self.external_contract.robot, self.contract
        )
        self.observation_builder = SourceObservationBuilder(
            self.external_contract, self.contract, self.mapping
        )
        self.action_converter = SourceActionConverter(
            self.external_contract, self.contract, self.mapping
        )

        # Multi-input/output graphs are rejected unless the contract explicitly
        # describes a supported recurrent state format, which is not implemented.
        if (
            len(self.signature.input_names) != 1
            or len(self.signature.output_names) != 1
        ):
            raise ValueError(
                "external adapter currently supports exactly one ONNX input and "
                "one output"
            )
        self._input_name = self.external_contract.inference.primary_input_name
        self._output_name = self.external_contract.inference.primary_output_name
        self._input_dim = int(
            self.external_contract.inference.input_shapes[0][-1]
        )
        self._output_dim = int(
            self.external_contract.inference.output_shapes[0][-1]
        )

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.use_deterministic_compute = True
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        self._source_prev_action = np.zeros(
            self.external_contract.action_dim, dtype=np.float32
        )
        self._target_prev_action = np.zeros(
            self.contract.num_joints, dtype=np.float32
        )
        self._last_source_observation: SourceObservation | None = None
        self._last_source_action: NDArray[np.float32] | None = None
        self._last_target_action: NDArray[np.float32] | None = None
        self._last_conversion: ActionConversion | None = None
        self._last_context: PolicyStepContext | None = None
        self.step_count = 0
        self.clipped_action_count = 0

    # ------------------------------------------------------------------
    # Sidecar-shaped identity
    # ------------------------------------------------------------------
    @property
    def policy_id(self) -> str:
        return self.external_contract.identity.policy_id

    @property
    def sidecar(self) -> ExternalPolicyMetadataView:
        return ExternalPolicyMetadataView(
            policy_id=self.policy_id,
            policy_name=self.policy_id,
            variant_name="external_reference",
            seed=self.external_contract.identity.training_seed,
            onnx_sha256=self.onnx_sha256,
            source="external_reference",
            engine_origin=self.external_contract.identity.training_backend,
            obs_dim=self.external_contract.observation_dim,
            action_dim=self.external_contract.action_dim,
            joint_names=self.contract.joint_names,
            notes=self.external_contract.notes,
        )

    # ------------------------------------------------------------------
    # Public conversion / observation APIs
    # ------------------------------------------------------------------
    def source_observation_from_context(
        self, context: PolicyStepContext
    ) -> NDArray[np.float32]:
        """Build the source input without mutating policy history."""
        # A non-mutating preview uses a separate builder so parity checks cannot
        # accidentally advance the live history buffer.
        preview = SourceObservationBuilder(
            self.external_contract, self.contract, self.mapping
        )
        previous = (
            context.source_prev_action
            if context.source_prev_action is not None
            else self._source_prev_action
        )
        return preview.build(
            context, source_prev_action=previous
        ).vector

    def source_action_to_target_action(
        self, source_action: ArrayLike
    ) -> NDArray[np.float32]:
        """Convert one source-native action without updating adapter state."""
        return self.action_converter.convert(source_action).target_action

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Run inference from the canonical 78-D observation alone.

        Policies that require base linear velocity, quaternion orientation, or
        a gait clock cannot be driven through this path; callers must use
        :meth:`predict_from_context` with raw state.
        """
        context = PolicyStepContext.from_canonical_observation(obs)
        return self.predict_from_context(context)

    def predict_from_context(self, context: PolicyStepContext) -> NDArray[np.float32]:
        """Run one deterministic source inference and return a canonical action."""
        context = context.validated(
            self.contract, self.external_contract.action_dim
        )
        previous = (
            context.source_prev_action
            if context.source_prev_action is not None
            else self._source_prev_action
        )
        source_observation = self.observation_builder.build(
            context, source_prev_action=previous
        )
        source_action = self._run_source_inference(source_observation.vector)
        clipped, _ = self.action_converter.clip_source_action(source_action)
        conversion = self.action_converter.convert(source_action)
        if conversion.clipped:
            self.clipped_action_count += 1

        self._source_prev_action = self.action_converter.previous_action_value(
            source_action
        )
        self._target_prev_action = conversion.target_action.copy()
        self._last_source_observation = source_observation
        self._last_source_action = clipped.astype(np.float32)
        self._last_target_action = conversion.target_action.copy()
        self._last_conversion = conversion
        self._last_context = context
        self.step_count += 1
        return conversion.target_action.copy()

    def _run_source_inference(
        self, source_observation: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        array = np.asarray(source_observation, dtype=np.float32).reshape(-1)
        if array.shape != (self._input_dim,):
            raise ValueError(
                f"source observation has shape {array.shape}, expected "
                f"({self._input_dim},)"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("source observation contains non-finite values")
        output = self.session.run(
            [self._output_name],
            {self._input_name: array.reshape(1, -1)},
        )[0]
        action = np.asarray(output, dtype=np.float32).reshape(-1)
        if action.shape != (self._output_dim,):
            raise ValueError(
                f"source policy output has shape {action.shape}, expected "
                f"({self._output_dim},)"
            )
        if not np.all(np.isfinite(action)):
            raise ValueError("source policy output contains non-finite values")
        return action

    # ------------------------------------------------------------------
    # Reset / state
    # ------------------------------------------------------------------
    def reset_episode(self, seed: int | None = None) -> None:
        """Clear every episode-scoped adapter state field."""
        del seed  # inference is deterministic; no adapter RNG exists
        self.observation_builder.reset()
        self._source_prev_action = np.zeros(
            self.external_contract.action_dim, dtype=np.float32
        )
        self._target_prev_action = np.zeros(
            self.contract.num_joints, dtype=np.float32
        )
        self._last_source_observation = None
        self._last_source_action = None
        self._last_target_action = None
        self._last_conversion = None
        self._last_context = None
        self.step_count = 0
        self.clipped_action_count = 0

    @property
    def source_prev_action(self) -> NDArray[np.float32]:
        return self._source_prev_action.copy()

    @property
    def target_prev_action(self) -> NDArray[np.float32]:
        return self._target_prev_action.copy()

    @property
    def last_source_observation(self) -> SourceObservation | None:
        return self._last_source_observation

    @property
    def last_source_action(self) -> NDArray[np.float32] | None:
        if self._last_source_action is None:
            return None
        return self._last_source_action.copy()

    @property
    def last_target_action(self) -> NDArray[np.float32] | None:
        if self._last_target_action is None:
            return None
        return self._last_target_action.copy()

    @property
    def last_conversion(self) -> ActionConversion | None:
        return self._last_conversion

    # ------------------------------------------------------------------
    # Fingerprints / metadata
    # ------------------------------------------------------------------
    def _file_sha256(self, name: str) -> str:
        path = _ADAPTER_DIR / name
        return sha256_file(path) if path.is_file() else "missing"

    def behavioral_fingerprint(self) -> dict[str, Any]:
        """All adapter inputs that can change a lockstep episode."""
        contract = self.external_contract
        mapping_payload = {
            "source_joint_names": list(contract.robot.source_joint_names),
            "target_joint_names": list(contract.robot.target_joint_names),
            "action_joint_names": list(contract.robot.action_joint_names),
            "observation_joint_names": list(
                contract.robot.observation_joint_names
            ),
            "joint_aliases": contract.robot.joint_aliases,
            "joint_signs": contract.robot.joint_signs,
            "joint_position_offsets": contract.robot.joint_position_offsets,
        }
        observation_payload = {
            "terms": [term.model_dump(mode="json") for term in contract.observations.terms],
            "history_layout": contract.observations.history_layout,
            "frame_transform": contract.inference.frame_transform.model_dump(
                mode="json"
            ),
            "quaternion_convention": contract.inference.quaternion_convention,
        }
        action_payload = {
            "semantics": contract.action.semantics,
            "clip": contract.action.clip,
            "clip_before_prev_action": contract.action.clip_before_prev_action,
            "source_action_scale": list(contract.robot.source_action_scale),
            "source_q_default": list(contract.robot.source_q_default),
            "target_action_scale": float(self.contract.action_scale),
            "target_q_default": self.contract.q_default.tolist(),
        }
        actuator_payload = {
            "source_kp": list(contract.robot.source_kp),
            "source_kd": list(contract.robot.source_kd),
            "source_tau_limit": list(contract.robot.source_tau_limit),
            "target_kp": [joint.kp for joint in self.contract.joints],
            "target_kd": [joint.kd for joint in self.contract.joints],
            "target_tau_limit": [joint.tau_limit for joint in self.contract.joints],
            "translation": contract.actuators.translation,
        }
        payload = {
            "adapter_schema_version": contract.adapter_schema_version,
            "adapter_implementation_version": ADAPTER_IMPLEMENTATION_VERSION,
            "external_contract_sha256": contract.digest(),
            "onnx_sha256": self.onnx_sha256,
            "mapping_sha256": canonical_sha256(mapping_payload),
            "observation_config_sha256": canonical_sha256(observation_payload),
            "action_config_sha256": canonical_sha256(action_payload),
            "actuator_profile_sha256": canonical_sha256(actuator_payload),
            "observation_implementation_sha256": self._file_sha256(
                "observations.py"
            ),
            "action_implementation_sha256": self._file_sha256("actions.py"),
            "mapping_implementation_sha256": self._file_sha256("mapping.py"),
            "adapter_implementation_sha256": self._file_sha256(
                "isaac_lab_adapter.py"
            ),
            "history_implementation_version": "history_v1",
            "normalization_embedded": contract.inference.normalization_embedded,
            "control_hz": float(contract.inference.control_hz),
            "control_period_sec": 1.0 / float(contract.inference.control_hz),
            "source_provenance_id": (
                f"{contract.identity.policy_id}@{contract.identity.source_revision}"
            ),
            "source_provenance_level": contract.identity.policy_provenance,
            "training_backend": contract.identity.training_backend,
            "target_contract_sha256": canonical_sha256(
                self.contract.model_dump(mode="json")
            ),
        }
        return payload

    def adapter_fingerprint(self) -> str:
        return canonical_sha256(self.behavioral_fingerprint())

    def provenance_record(self) -> dict[str, Any]:
        identity = self.external_contract.identity
        level = identity.policy_provenance
        is_calibrated = False
        if level == PROVENANCE_SYNTHETIC:
            is_rl: bool | None = False
            description = (
                "synthetic adapter fixture with training_backend='none'; not a "
                "trained locomotion policy and never genuine transfer evidence"
            )
        elif level == PROVENANCE_VERIFIED_ISAAC_LAB_PHYSX:
            is_rl = True
            description = (
                "externally sourced policy with documented Isaac Lab training "
                "provenance and a PhysX training backend; adapter contract "
                "verified against the target contract"
            )
        elif level == PROVENANCE_EXTERNAL:
            is_rl = None
            description = (
                "externally sourced policy with documented provenance; training "
                "backend is declared but was not independently reproduced by "
                "this benchmark"
            )
        else:
            is_rl = None
            description = (
                "external policy artifact whose training provenance is "
                "unverified"
            )
        return {
            "policy_id": identity.policy_id,
            "policy_sha256": self.onnx_sha256,
            "engine_origin": identity.training_backend,
            "source": "external_reference",
            "is_calibrated": is_calibrated,
            "is_reinforcement_learning_policy": is_rl,
            "description": description,
            "policy_provenance": level,
            "training_framework": identity.training_framework,
            "training_framework_version": identity.training_framework_version,
            "training_backend": identity.training_backend,
            "training_task": identity.training_task,
            "training_seed": identity.training_seed,
            "source_revision": identity.source_revision,
            "source_artifact_sha256": identity.source_artifact_sha256 or None,
            "license": identity.license,
            "compatibility_status": self.compatibility.status,
            "external_contract_sha256": self.external_contract.digest(),
            "adapter_fingerprint": self.adapter_fingerprint(),
            "source_robot_model": identity.policy_source,
        }

    def disturbance_compatibility(self) -> dict[str, str]:
        """Honest per-axis compatibility notes for this adapted policy."""
        material_gain = any(
            value > self.external_contract.actuators.kp_relative_tolerance
            for value in self.compatibility.kp_differences.values()
        ) or any(
            value > self.external_contract.actuators.kd_relative_tolerance
            for value in self.compatibility.kd_differences.values()
        ) or any(
            value > self.external_contract.actuators.tau_limit_relative_tolerance
            for value in self.compatibility.tau_limit_differences.values()
        )
        unnoised_extra = tuple(
            term.name
            for term in self.external_contract.observations.terms
            if term.name in ("base_lin_vel", "quaternion", "gait_phase")
        )
        noise_note = "canonical_52d_inherited"
        if unnoised_extra:
            noise_note += "; unnoised_extra_terms=" + ",".join(unnoised_extra)
        return {
            "friction_scale": "compatible",
            "payload_mass_kg": "compatible",
            "push_impulse_mps": "compatible",
            "actuator_delay_ms": "compatible",
            "obs_noise_scale": noise_note,
            "pd_kp_kd_drop": (
                "target_profile_relative" if material_gain else "compatible"
            ),
            "solver_dt_scale": "compatible",
        }

    def get_policy_metadata(self) -> dict[str, Any]:
        identity = self.external_contract.identity
        return {
            "adapter_kind": "isaac_lab_external",
            "adapter_implementation_version": ADAPTER_IMPLEMENTATION_VERSION,
            "onnx_path": str(self.onnx_path),
            "contract_path": str(self.contract_path),
            "artifact_sha256": self.onnx_sha256,
            "onnx_signature": self.signature.to_dict(),
            "signature_notes": list(self.signature_notes),
            "identity": identity.model_dump(mode="json"),
            "source_robot_model": self.external_contract.robot.source_robot_model,
            "target_robot_model": self.external_contract.robot.target_robot_model,
            "source_joint_names": list(
                self.external_contract.robot.source_joint_names
            ),
            "target_joint_names": list(
                self.external_contract.robot.target_joint_names
            ),
            "action_joint_names": list(
                self.external_contract.robot.action_joint_names
            ),
            "observation_terms": list(
                self.external_contract.observations.term_names
            ),
            "source_observation_dim": self.external_contract.observation_dim,
            "source_action_dim": self.external_contract.action_dim,
            "target_action_dim": self.contract.num_joints,
            "control_hz": float(self.external_contract.inference.control_hz),
            "history_required": self.external_contract.observations.history_required,
            "history_layout": self.external_contract.observations.history_layout,
            "normalization_embedded": (
                self.external_contract.inference.normalization_embedded
            ),
            "training_backend": identity.training_backend,
            "source_actuator_profile": {
                "kp": list(self.external_contract.robot.source_kp),
                "kd": list(self.external_contract.robot.source_kd),
                "tau_limit": list(self.external_contract.robot.source_tau_limit),
                "action_scale": list(
                    self.external_contract.robot.source_action_scale
                ),
                "q_default": list(self.external_contract.robot.source_q_default),
            },
            "target_actuator_profile": {
                "kp": [joint.kp for joint in self.contract.joints],
                "kd": [joint.kd for joint in self.contract.joints],
                "tau_limit": [joint.tau_limit for joint in self.contract.joints],
                "action_scale": float(self.contract.action_scale),
                "q_default": self.contract.q_default.tolist(),
            },
            "actuator_differences": {
                "kp_relative": self.compatibility.kp_differences,
                "kd_relative": self.compatibility.kd_differences,
                "tau_limit_relative": self.compatibility.tau_limit_differences,
            },
            "compatibility": self.compatibility.to_dict(),
            "disturbance_compatibility": self.disturbance_compatibility(),
            "joint_mapping": self.mapping.validate(),
            "adapter_fingerprint": self.adapter_fingerprint(),
            "behavioral_fingerprint": self.behavioral_fingerprint(),
            "provenance": self.provenance_record(),
            "step_count": self.step_count,
            "clipped_action_count": self.clipped_action_count,
            "source_observation_diagnostic_dim": self.external_contract.observation_dim,
        }

    def is_executable(self) -> bool:
        return self.compatibility.status in (
            COMPATIBLE,
            COMPATIBLE_WITH_EXPLICIT_ADAPTER,
        ) and self.external_contract.identity.policy_provenance != PROVENANCE_UNVERIFIED


__all__ = [
    "ADAPTER_IMPLEMENTATION_VERSION",
    "ExternalPolicyMetadataView",
    "IsaacLabPolicyAdapter",
]
