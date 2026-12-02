"""Deterministic parity evidence for the external-policy adapter.

The helpers separate four kinds of evidence:

* Level A: pure joint/quaternion/frame/action mapping math;
* Level B: source-format observation reconstruction against an independent
  expected vector;
* Level C: source-native ONNX inference against an independently computed
  expected source action;
* Level D: source-engine trace replay, which is only available when genuine
  upstream traces exist (none are fabricated here).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .contract import ExternalPolicyContract
from .isaac_lab_adapter import IsaacLabPolicyAdapter
from .mapping import (
    JointMapping,
    projected_gravity_for_source,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    rotation_vector_to_source,
)
from .observations import PolicyStepContext


@dataclass(slots=True)
class ParityReport:
    """Machine-readable adapter parity result."""

    level_a: dict[str, Any]
    level_b: dict[str, Any] | None
    level_c: dict[str, Any] | None
    level_d_available: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        checks = [self.level_a]
        if self.level_b is not None:
            checks.append(self.level_b)
        if self.level_c is not None:
            checks.append(self.level_c)
        return all(bool(check.get("passed", False)) for check in checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "level_a": self.level_a,
            "level_b": self.level_b,
            "level_c": self.level_c,
            "level_d_available": self.level_d_available,
            "notes": list(self.notes),
        }


def verify_mapping(mapping: JointMapping) -> dict[str, Any]:
    """Level A joint-permutation checks with an exact round trip."""
    details = mapping.validate()
    source_values = np.arange(mapping.source_dim, dtype=np.float64) + 0.25
    target = mapping.source_order_vector_to_target(source_values)
    recovered = mapping.target_order_vector_to_source(target)
    round_trip_error = float(np.max(np.abs(recovered - source_values)))
    permutations_unique = len(set(mapping.source_to_target_index)) == len(
        mapping.source_to_target_index
    )
    return {
        "passed": bool(
            permutations_unique
            and round_trip_error == 0.0
            and (not mapping.is_full or details["bijective_round_trip"])
        ),
        "round_trip_max_abs_error": round_trip_error,
        "permutation_unique": permutations_unique,
        **details,
    }


def verify_quaternion_math() -> dict[str, Any]:
    """Level A quaternion reorder, sign, and projected-gravity checks."""
    quaternions = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.7071067811865476, 0.0, 0.0, 0.7071067811865476],
            [0.5, 0.5, 0.5, 0.5],
            [0.6532814824381883, -0.2705980500730985, 0.2705980500730985, 0.6532814824381883],
        ]
    )
    round_trip = quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(quaternions))
    exact_round_trip = bool(np.array_equal(round_trip, quaternions))
    single_round_trip = bool(
        np.array_equal(
            quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(quaternions[1])), quaternions[1]
        )
    )
    # q and -q represent the same rotation.
    gravity = projected_gravity_for_source(
        quaternions[1], _identity_transform()
    )
    gravity_negative = projected_gravity_for_source(
        -quaternions[1], _identity_transform()
    )
    sign_equivalent = bool(np.allclose(gravity, gravity_negative, atol=1e-12))
    return {
        "passed": exact_round_trip and single_round_trip and sign_equivalent,
        "exact_round_trip": exact_round_trip,
        "single_round_trip": single_round_trip,
        "quaternion_sign_equivalent_gravity": sign_equivalent,
        "gravity_at_plus_90_yaw": gravity.tolist(),
    }


def _identity_transform():
    from .contract import FrameTransformSpec

    return FrameTransformSpec()


def verify_frame_transform(
    contract: ExternalPolicyContract,
) -> dict[str, Any]:
    """Level A fixed target-body -> source-body frame checks."""
    from .contract import FrameTransformSpec

    transform = contract.inference.frame_transform
    if transform.is_identity:
        vector = np.array([1.0, 2.0, 3.0])
        transformed = rotation_vector_to_source(vector, transform)
        return {
            "passed": bool(np.array_equal(transformed, vector)),
            "identity": True,
            "max_abs_error": float(np.max(np.abs(transformed - vector))),
        }
    matrix = np.asarray(transform.target_to_source_rotation, dtype=np.float64)
    vector = np.array([0.3, -0.2, 0.9])
    transformed = rotation_vector_to_source(vector, transform)
    expected = matrix @ vector
    return {
        "passed": bool(np.allclose(transformed, expected, atol=0.0, rtol=0.0)),
        "identity": False,
        "max_abs_error": float(np.max(np.abs(transformed - expected))),
        "orthonormal_error": float(
            np.max(np.abs(matrix @ matrix.T - np.eye(3)))
        ),
    }


def verify_action_target_preservation(
    adapter: IsaacLabPolicyAdapter,
    source_action: ArrayLike,
) -> dict[str, Any]:
    """Level A action conversion preserves the intended target joint positions."""
    conversion = adapter.action_converter.convert(source_action)
    reconstructed = adapter.action_converter.target_action_to_target_positions(
        conversion.target_action
    )
    error = float(
        np.max(np.abs(reconstructed - conversion.target_desired_positions))
    )
    return {
        "passed": error <= 1e-6,
        "max_abs_position_error": error,
        "source_action": conversion.source_action.tolist(),
        "target_action": conversion.target_action.tolist(),
        "target_positions": conversion.target_desired_positions.tolist(),
        "reconstructed_positions": reconstructed.tolist(),
        "clipped": conversion.clipped,
    }


def verify_observation_reconstruction(
    adapter: IsaacLabPolicyAdapter,
    context: PolicyStepContext,
    expected_source_observation: ArrayLike,
) -> dict[str, Any]:
    """Level B source-format observation parity against an independent builder."""
    actual = adapter.source_observation_from_context(context)
    expected = np.asarray(expected_source_observation, dtype=np.float32).reshape(-1)
    if actual.shape != expected.shape:
        return {
            "passed": False,
            "max_abs_error": None,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
        }
    error = float(np.max(np.abs(actual.astype(np.float64) - expected)))
    return {
        "passed": error <= 1e-6,
        "max_abs_error": error,
        "actual_shape": list(actual.shape),
    }


def verify_source_inference(
    adapter: IsaacLabPolicyAdapter,
    context: PolicyStepContext,
    expected_source_action: ArrayLike,
) -> dict[str, Any]:
    """Level C source-native inference parity against an independent result."""
    # Use a preview builder so live history is not advanced twice.
    from .observations import SourceObservationBuilder

    preview = SourceObservationBuilder(
        adapter.external_contract, adapter.contract, adapter.mapping
    )
    source_observation = preview.build(context).vector
    actual = adapter._run_source_inference(source_observation)
    expected = np.asarray(expected_source_action, dtype=np.float32).reshape(-1)
    if actual.shape != expected.shape:
        return {
            "passed": False,
            "max_abs_error": None,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
        }
    error = float(np.max(np.abs(actual.astype(np.float64) - expected)))
    return {
        "passed": error <= 1e-6,
        "max_abs_error": error,
        "source_observation": source_observation.tolist(),
        "source_action": actual.tolist(),
    }


def run_parity_suite(
    adapter: IsaacLabPolicyAdapter,
    context: PolicyStepContext | None = None,
    *,
    expected_source_observation: ArrayLike | None = None,
    expected_source_action: ArrayLike | None = None,
    source_action: ArrayLike | None = None,
    expected_target_action: ArrayLike | None = None,
) -> ParityReport:
    """Run every mathematically verifiable adapter parity level."""
    level_a: dict[str, Any] = {
        "joint_mapping": verify_mapping(adapter.mapping),
        "quaternion": verify_quaternion_math(),
        "frame_transform": verify_frame_transform(adapter.external_contract),
    }
    if source_action is None:
        source_action = np.zeros(adapter.external_contract.action_dim)
    action_check = verify_action_target_preservation(adapter, source_action)
    if expected_target_action is not None:
        expected = np.asarray(expected_target_action, dtype=np.float32).reshape(-1)
        actual = adapter.action_converter.convert(source_action).target_action
        action_check["expected_target_max_abs_error"] = float(
            np.max(np.abs(actual.astype(np.float64) - expected))
        )
        action_check["expected_target_passed"] = bool(
            action_check["expected_target_max_abs_error"] <= 1e-6
        )
        action_check["passed"] = bool(
            action_check["passed"] and action_check["expected_target_passed"]
        )
    level_a["action"] = action_check
    level_a["passed"] = all(
        bool(check.get("passed", False)) for check in level_a.values()
    )

    level_b = None
    level_c = None
    if context is not None:
        if expected_source_observation is not None:
            level_b = verify_observation_reconstruction(
                adapter, context, expected_source_observation
            )
        if expected_source_action is not None:
            level_c = verify_source_inference(
                adapter, context, expected_source_action
            )
    return ParityReport(
        level_a=level_a,
        level_b=level_b,
        level_c=level_c,
        level_d_available=False,
        notes=[
            "Level D source-engine trace parity is unavailable unless genuine "
            "upstream PhysX/Isaac traces are supplied; none are fabricated."
        ],
    )


__all__ = [
    "ParityReport",
    "run_parity_suite",
    "verify_action_target_preservation",
    "verify_frame_transform",
    "verify_mapping",
    "verify_observation_reconstruction",
    "verify_quaternion_math",
    "verify_source_inference",
]
