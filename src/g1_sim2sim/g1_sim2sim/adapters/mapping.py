"""Joint, quaternion, and coordinate-frame mapping for external policies.

The mapping is derived from explicit source and target joint-name lists. It is
never a hard-coded universal permutation. Joint names are matched by name (with
optional, explicitly justified aliases); equal joint sets must be bijective.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..contract import G1Contract, compute_projected_gravity
from .contract import FrameTransformSpec, JointContractSpec

QuaternionConvention = Literal["wxyz", "xyzw"]


def _quaternion_array(
    quaternion: ArrayLike, convention: QuaternionConvention
) -> tuple[NDArray[np.float64], bool]:
    array = np.asarray(quaternion, dtype=np.float64)
    single = array.ndim == 1
    if single:
        array = array.reshape(1, 4)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(
            f"quaternion must have shape (4,) or (N, 4), got "
            f"{np.asarray(quaternion).shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("quaternion contains non-finite values")
    norms = np.linalg.norm(array, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("quaternion norm must be non-zero")
    return array, single


def quat_xyzw_to_wxyz(quaternion: ArrayLike) -> NDArray[np.float64]:
    """Convert ``[x, y, z, w]`` to ``[w, x, y, z]`` without renormalizing."""
    array, single = _quaternion_array(quaternion, "xyzw")
    converted = array[:, [3, 0, 1, 2]]
    return converted[0] if single else converted


def quat_wxyz_to_xyzw(quaternion: ArrayLike) -> NDArray[np.float64]:
    """Convert ``[w, x, y, z]`` to ``[x, y, z, w]`` without renormalizing."""
    array, single = _quaternion_array(quaternion, "wxyz")
    converted = array[:, [1, 2, 3, 0]]
    return converted[0] if single else converted


def normalize_quaternion_wxyz(quaternion: ArrayLike) -> NDArray[np.float64]:
    array, single = _quaternion_array(quaternion, "wxyz")
    normalized = array / np.linalg.norm(array, axis=1, keepdims=True)
    return normalized[0] if single else normalized


def quat_wxyz_to_matrix(quaternion: ArrayLike) -> NDArray[np.float64]:
    """Return the active body-to-world rotation matrix for a wxyz quaternion."""
    w, x, y, z = normalize_quaternion_wxyz(quaternion)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_conjugate_wxyz(quaternion: ArrayLike) -> NDArray[np.float64]:
    array, single = _quaternion_array(quaternion, "wxyz")
    conjugated = array * np.array([1.0, -1.0, -1.0, -1.0])
    return conjugated[0] if single else conjugated


def quat_multiply_wxyz(
    left: ArrayLike, right: ArrayLike
) -> NDArray[np.float64]:
    """Hamilton product ``left ⊗ right`` for single or batched wxyz quaternions."""
    left_array, left_single = _quaternion_array(left, "wxyz")
    right_array, right_single = _quaternion_array(right, "wxyz")
    if left_array.shape[0] != right_array.shape[0]:
        if left_array.shape[0] == 1:
            left_array = np.repeat(left_array, right_array.shape[0], axis=0)
        elif right_array.shape[0] == 1:
            right_array = np.repeat(right_array, left_array.shape[0], axis=0)
        else:
            raise ValueError("batched quaternion shapes must match or broadcast")
    lw, lx, ly, lz = left_array.T
    rw, rx, ry, rz = right_array.T
    result = np.stack(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        axis=1,
    )
    return result[0] if (left_single and right_single) else result


def rotation_vector_to_source(
    vector: ArrayLike, frame_transform: FrameTransformSpec
) -> NDArray[np.float64]:
    """Express a target-body vector in the source body frame."""
    array = np.asarray(vector, dtype=np.float64).reshape(-1)
    if array.shape != (3,):
        raise ValueError(f"vector must have shape (3,), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("vector contains non-finite values")
    if frame_transform.is_identity:
        return array.copy()
    matrix = np.asarray(frame_transform.target_to_source_rotation, dtype=np.float64)
    return matrix @ array


def quaternion_to_source_frame(
    quaternion_wxyz: ArrayLike, frame_transform: FrameTransformSpec
) -> NDArray[np.float64]:
    """Express a target-body-to-world quaternion in the source body frame.

    ``target_to_source_rotation`` maps a target-body vector into the source body
    frame. The corresponding orientation transform is
    ``q_source = q_target ⊗ conj(q_frame)``.
    """
    target = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(-1)
    if target.shape != (4,):
        raise ValueError(f"quaternion must have shape (4,), got {target.shape}")
    if frame_transform.is_identity:
        return normalize_quaternion_wxyz(target)
    if frame_transform.target_to_source_quaternion_wxyz is None:
        raise ValueError(
            "non-identity frame transform requires "
            "target_to_source_quaternion_wxyz for orientation terms"
        )
    frame = np.asarray(
        frame_transform.target_to_source_quaternion_wxyz, dtype=np.float64
    )
    frame = frame / np.linalg.norm(frame)
    result = quat_multiply_wxyz(target, quat_conjugate_wxyz(frame))
    return normalize_quaternion_wxyz(result)


def projected_gravity_for_source(
    quaternion_wxyz: ArrayLike,
    frame_transform: FrameTransformSpec,
) -> NDArray[np.float64]:
    """Projected gravity in the source body frame from a target-body quaternion."""
    target_gravity = compute_projected_gravity(quaternion_wxyz)
    if frame_transform.is_identity:
        return target_gravity
    matrix = np.asarray(frame_transform.target_to_source_rotation, dtype=np.float64)
    return matrix @ target_gravity


@dataclass(slots=True, frozen=True)
class JointMapping:
    """Validated source-to-target joint mapping.

    ``source_to_target[i]`` is the target canonical index for source joint
    ``i``. ``source_order_positions_to_target`` applies
    ``q_target = sign * q_source + offset`` for every mapped joint. Unmapped
    target joints are filled with the provided value (canonical zero action
    holds them at their default target pose).
    """

    source_names: tuple[str, ...]
    target_names: tuple[str, ...]
    target_contract: G1Contract
    source_to_target_index: tuple[int, ...]
    signs: tuple[float, ...]
    offsets: tuple[float, ...]
    aliases: dict[str, str]

    @classmethod
    def from_contract(
        cls, joint_spec: JointContractSpec, target_contract: G1Contract
    ) -> "JointMapping":
        target_lookup = {
            name: index for index, name in enumerate(target_contract.joint_names)
        }
        indexes: list[int] = []
        resolved_names: list[str] = []
        for source_name in joint_spec.source_joint_names:
            target_name = joint_spec.resolved_target_name(source_name)
            if target_name not in target_lookup:
                raise ValueError(
                    f"source joint {source_name!r} maps to unknown target joint "
                    f"{target_name!r}"
                )
            indexes.append(target_lookup[target_name])
            resolved_names.append(target_name)
        if len(set(indexes)) != len(indexes):
            raise ValueError("joint mapping is not injective")
        signs = tuple(
            float(joint_spec.joint_signs.get(name, 1.0))
            for name in joint_spec.source_joint_names
        )
        offsets = tuple(
            float(joint_spec.joint_position_offsets.get(name, 0.0))
            for name in joint_spec.source_joint_names
        )
        return cls(
            source_names=tuple(joint_spec.source_joint_names),
            target_names=tuple(resolved_names),
            target_contract=target_contract,
            source_to_target_index=tuple(indexes),
            signs=signs,
            offsets=offsets,
            aliases=dict(joint_spec.joint_aliases),
        )

    @property
    def source_dim(self) -> int:
        return len(self.source_names)

    @property
    def target_dim(self) -> int:
        return self.target_contract.num_joints

    @property
    def is_full(self) -> bool:
        return set(self.target_names) == set(self.target_contract.joint_names)

    @property
    def is_bijective(self) -> bool:
        return self.is_full and len(set(self.target_names)) == len(self.target_names)

    @property
    def controlled_target_mask(self) -> NDArray[np.bool_]:
        mask = np.zeros(self.target_dim, dtype=bool)
        mask[list(self.source_to_target_index)] = True
        return mask

    @property
    def target_only_joint_names(self) -> tuple[str, ...]:
        mapped = set(self.target_names)
        return tuple(
            name for name in self.target_contract.joint_names if name not in mapped
        )

    def target_to_source_index(self) -> dict[int, int]:
        return {
            target: source
            for source, target in enumerate(self.source_to_target_index)
        }

    def source_order_vector_to_target(
        self, values: ArrayLike, *, fill_value: float = 0.0
    ) -> NDArray[np.float64]:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        if array.shape != (self.source_dim,):
            raise ValueError(
                f"source vector must have shape ({self.source_dim},), "
                f"got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("source vector contains non-finite values")
        output = np.full(self.target_dim, float(fill_value), dtype=np.float64)
        output[list(self.source_to_target_index)] = array
        return output

    def target_order_vector_to_source(self, values: ArrayLike) -> NDArray[np.float64]:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        if array.shape != (self.target_dim,):
            raise ValueError(
                f"target vector must have shape ({self.target_dim},), "
                f"got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("target vector contains non-finite values")
        return array[list(self.source_to_target_index)].copy()

    def source_positions_to_target(self, positions: ArrayLike) -> NDArray[np.float64]:
        source = np.asarray(positions, dtype=np.float64).reshape(-1)
        if source.shape != (self.source_dim,):
            raise ValueError(
                f"source positions must have shape ({self.source_dim},), "
                f"got {source.shape}"
            )
        signs = np.asarray(self.signs, dtype=np.float64)
        offsets = np.asarray(self.offsets, dtype=np.float64)
        mapped = signs * source + offsets
        return self.source_order_vector_to_target(mapped)

    def target_positions_to_source(self, positions: ArrayLike) -> NDArray[np.float64]:
        target = np.asarray(positions, dtype=np.float64).reshape(-1)
        if target.shape != (self.target_dim,):
            raise ValueError(
                f"target positions must have shape ({self.target_dim},), "
                f"got {target.shape}"
            )
        source = target[list(self.source_to_target_index)]
        signs = np.asarray(self.signs, dtype=np.float64)
        offsets = np.asarray(self.offsets, dtype=np.float64)
        return (source - offsets) / signs

    def source_velocities_to_target(self, velocities: ArrayLike) -> NDArray[np.float64]:
        source = np.asarray(velocities, dtype=np.float64).reshape(-1)
        if source.shape != (self.source_dim,):
            raise ValueError(
                f"source velocities must have shape ({self.source_dim},), "
                f"got {source.shape}"
            )
        signs = np.asarray(self.signs, dtype=np.float64)
        return self.source_order_vector_to_target(signs * source)

    def target_velocities_to_source(self, velocities: ArrayLike) -> NDArray[np.float64]:
        target = np.asarray(velocities, dtype=np.float64).reshape(-1)
        if target.shape != (self.target_dim,):
            raise ValueError(
                f"target velocities must have shape ({self.target_dim},), "
                f"got {target.shape}"
            )
        source = target[list(self.source_to_target_index)]
        signs = np.asarray(self.signs, dtype=np.float64)
        return source / signs

    def validate(self) -> dict[str, Any]:
        forward = np.zeros(self.target_dim, dtype=np.int64)
        forward[:] = -1
        for source, target in enumerate(self.source_to_target_index):
            forward[target] = source
        inverse: list[int] = []
        for target in range(self.target_dim):
            inverse.append(int(forward[target]))
        missing = [
            index for index, value in enumerate(inverse) if value < 0 and self.is_full
        ]
        round_trip = True
        if self.is_full:
            for source, target in enumerate(self.source_to_target_index):
                round_trip = round_trip and inverse[target] == source
        return {
            "source_dim": self.source_dim,
            "target_dim": self.target_dim,
            "source_to_target_index": list(self.source_to_target_index),
            "target_to_source_index": inverse,
            "is_full": self.is_full,
            "is_bijective": self.is_bijective,
            "bijective_round_trip": bool(round_trip),
            "target_only_joints": list(self.target_only_joint_names),
            "missing_target_indices": missing,
        }


__all__ = [
    "JointMapping",
    "QuaternionConvention",
    "normalize_quaternion_wxyz",
    "projected_gravity_for_source",
    "quat_conjugate_wxyz",
    "quat_multiply_wxyz",
    "quat_wxyz_to_matrix",
    "quat_wxyz_to_xyzw",
    "quat_xyzw_to_wxyz",
    "quaternion_to_source_frame",
    "rotation_vector_to_source",
]
