"""Reconstruct an external policy's exact observation from physical state.

The target benchmark supplies a 78-D canonical observation plus, when needed,
raw physical state. This module builds the *source* policy input without
assuming that the source has the same terms, order, scaling, default pose, or
history as the target.

Observation noise is deliberately inherited from the target canonical
observation for the four sensor terms it already covers. Additional raw-state
channels (base linear velocity, quaternion, gait phase) are unnoised because the
seven-axis disturbance suite does not define noise magnitudes for them. A
changed observation-noise protocol is therefore visible in the adapter metadata
rather than being invented here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..contract import G1Contract
from .contract import ExternalPolicyContract, ObservationTermSpec
from .mapping import (
    JointMapping,
    projected_gravity_for_source,
    quat_wxyz_to_xyzw,
    quaternion_to_source_frame,
    rotation_vector_to_source,
)
from ..inference.context import PolicyStepContext


class _TermHistory:
    """Deterministic oldest-to-newest history for one observation term."""

    def __init__(self, length: int, initialization: str) -> None:
        if length < 1:
            raise ValueError("history length must be positive")
        if initialization not in ("repeat_first", "zeros"):
            raise ValueError(f"unknown history initialization {initialization!r}")
        self.length = int(length)
        self.initialization = str(initialization)
        self._frames: list[NDArray[np.float64]] = []
        self._initialized = False

    def reset(self) -> None:
        self._frames.clear()
        self._initialized = False

    def update(self, value: NDArray[np.float64]) -> None:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(array)):
            raise ValueError("observation history value contains non-finite values")
        if not self._initialized:
            if self.initialization == "repeat_first":
                self._frames = [array.copy() for _ in range(self.length)]
            else:
                self._frames = [
                    np.zeros_like(array) for _ in range(self.length - 1)
                ]
                self._frames.append(array.copy())
            self._initialized = True
            return
        self._frames.append(array.copy())
        while len(self._frames) > self.length:
            self._frames.pop(0)

    def stacked(self) -> NDArray[np.float64]:
        if not self._initialized:
            raise RuntimeError("observation history has not been initialized")
        return np.concatenate(self._frames, axis=0)

    @property
    def initialized(self) -> bool:
        return self._initialized

    def snapshot(self) -> list[np.ndarray]:
        return [frame.copy() for frame in self._frames]


@dataclass(slots=True)
class SourceObservation:
    """Built source observation plus diagnostic per-term values."""

    vector: NDArray[np.float32]
    terms: dict[str, NDArray[np.float64]]
    history_frames: dict[str, list[NDArray[np.float64]]]
    noise_source_terms: tuple[str, ...]
    unnoised_terms: tuple[str, ...]

    @property
    def dim(self) -> int:
        return int(self.vector.shape[0])


class SourceObservationBuilder:
    """Build the source policy input from a :class:`PolicyStepContext`."""

    def __init__(
        self,
        contract: ExternalPolicyContract,
        target_contract: G1Contract,
        mapping: JointMapping,
    ) -> None:
        self.contract = contract
        self.target_contract = target_contract
        self.mapping = mapping
        self.observations = contract.observations
        self._histories = {
            term.name: _TermHistory(
                term.history_length, term.history_initialization
            )
            for term in self.observations.terms
        }
        self._observation_source_indices = [
            contract.robot.source_index(name)
            for name in contract.robot.observation_joint_names
        ]
        self._observation_source_q_default = np.asarray(
            [
                contract.robot.source_q_default[index]
                for index in self._observation_source_indices
            ],
            dtype=np.float64,
        )
        self._last_source_observation: SourceObservation | None = None
        self.update_count = 0

    @property
    def observation_dim(self) -> int:
        return self.observations.observation_dim

    def reset(self) -> None:
        for history in self._histories.values():
            history.reset()
        self._last_source_observation = None
        self.update_count = 0

    @property
    def last_source_observation(self) -> SourceObservation | None:
        return self._last_source_observation

    # ------------------------------------------------------------------
    # Term reconstruction helpers
    # ------------------------------------------------------------------
    def _target_dof_pos_from_context(
        self, context: PolicyStepContext
    ) -> NDArray[np.float64]:
        n = self.target_contract.num_joints
        if context.canonical_observation is not None:
            section = self.target_contract.observation_slices["dof_pos"]
            scale = float(self.target_contract.observation.dof_pos_scale)
            return (
                context.canonical_observation[section].astype(np.float64) / scale
                + self.target_contract.q_default
            )
        if context.joint_pos is not None:
            return context.joint_pos.copy()
        raise ValueError(
            "source joint_pos_rel requires either canonical_observation or raw "
            "joint_pos"
        )

    def _target_dof_vel_from_context(
        self, context: PolicyStepContext
    ) -> NDArray[np.float64]:
        n = self.target_contract.num_joints
        if context.canonical_observation is not None:
            section = self.target_contract.observation_slices["dof_vel"]
            scale = float(self.target_contract.observation.dof_vel_scale)
            return context.canonical_observation[section].astype(np.float64) / scale
        if context.joint_vel is not None:
            return context.joint_vel.copy()
        raise ValueError(
            "source joint_vel_rel requires either canonical_observation or raw "
            "joint_vel"
        )

    def _base_ang_vel(
        self, context: PolicyStepContext
    ) -> tuple[NDArray[np.float64], bool]:
        if context.canonical_observation is not None:
            section = self.target_contract.observation_slices["base_ang_vel"]
            scale = float(self.target_contract.observation.base_ang_vel_scale)
            return (
                context.canonical_observation[section].astype(np.float64) / scale,
                True,
            )
        if context.base_ang_vel_body is not None:
            return context.base_ang_vel_body.copy(), False
        raise ValueError(
            "source base_ang_vel requires canonical_observation or raw "
            "base_ang_vel_body"
        )

    def _projected_gravity(
        self, context: PolicyStepContext
    ) -> tuple[NDArray[np.float64], bool]:
        if context.canonical_observation is not None:
            section = self.target_contract.observation_slices["projected_gravity"]
            scale = float(
                self.target_contract.observation.projected_gravity_scale
            )
            return (
                context.canonical_observation[section].astype(np.float64) / scale,
                True,
            )
        if context.projected_gravity is not None:
            return context.projected_gravity.copy(), False
        if context.base_quat_wxyz is not None:
            return projected_gravity_for_source(
                context.base_quat_wxyz, self.contract.inference.frame_transform
            ), False
        raise ValueError(
            "source projected_gravity requires canonical_observation, raw "
            "projected_gravity, or a base quaternion"
        )

    def _command(
        self, context: PolicyStepContext
    ) -> tuple[NDArray[np.float64], bool]:
        if context.canonical_observation is not None:
            section = self.target_contract.observation_slices["cmd_vel"]
            scale = np.asarray(
                self.target_contract.observation.cmd_vel_scale, dtype=np.float64
            )
            return (
                context.canonical_observation[section].astype(np.float64) / scale,
                True,
            )
        if context.cmd_vel is not None:
            return context.cmd_vel.copy(), False
        raise ValueError(
            "source velocity_command requires canonical_observation or cmd_vel"
        )

    def _term_value(
        self,
        term: ObservationTermSpec,
        context: PolicyStepContext,
        source_prev_action: NDArray[np.float32] | None,
    ) -> tuple[NDArray[np.float64], bool]:
        """Return raw term value and whether it inherits canonical noise."""
        transform = self.contract.inference.frame_transform
        if term.name == "base_ang_vel":
            value, noised = self._base_ang_vel(context)
            return rotation_vector_to_source(value, transform), noised
        if term.name == "base_lin_vel":
            if context.base_lin_vel_body is None:
                raise ValueError(
                    "source base_lin_vel requires raw base_lin_vel_body; the "
                    "canonical 78-D observation does not contain it"
                )
            return (
                rotation_vector_to_source(context.base_lin_vel_body, transform),
                False,
            )
        if term.name == "projected_gravity":
            value, noised = self._projected_gravity(context)
            return rotation_vector_to_source(value, transform), noised
        if term.name == "velocity_command":
            value, _ = self._command(context)
            # The canonical command slice is never noised by the seven-axis
            # disturbance suite.
            return rotation_vector_to_source(value, transform), False
        if term.name == "joint_pos_rel":
            target_positions = self._target_dof_pos_from_context(context)
            source_positions = self.mapping.target_positions_to_source(
                target_positions
            )
            value = (
                source_positions[self._observation_source_indices]
                - self._observation_source_q_default
            )
            return value, context.canonical_observation is not None
        if term.name == "joint_vel_rel":
            target_velocities = self._target_dof_vel_from_context(context)
            source_velocities = self.mapping.target_velocities_to_source(
                target_velocities
            )
            return source_velocities[self._observation_source_indices], (
                context.canonical_observation is not None
            )
        if term.name == "prev_action":
            if source_prev_action is None:
                if context.source_prev_action is not None:
                    source_prev_action = context.source_prev_action
                else:
                    raise ValueError(
                        "source prev_action requires explicit source-native "
                        "previous-action state"
                    )
            value = np.asarray(source_prev_action, dtype=np.float64).reshape(-1)
            if value.shape != (self.contract.action_dim,):
                raise ValueError(
                    "source prev_action must have shape "
                    f"({self.contract.action_dim},), got {value.shape}"
                )
            return value, False
        if term.name == "quaternion":
            if context.base_quat_wxyz is None:
                raise ValueError(
                    "source quaternion observation requires raw base_quat_wxyz"
                )
            value = quaternion_to_source_frame(
                context.base_quat_wxyz, transform
            )
            if term.quaternion_convention == "xyzw":
                value = quat_wxyz_to_xyzw(value)
            return np.asarray(value, dtype=np.float64), False
        if term.name == "gait_phase":
            if context.sim_time is None:
                raise ValueError(
                    "source gait_phase requires a simulation timestamp"
                )
            period = float(term.parameters["period_sec"])
            phase = (float(context.sim_time) / period) % 1.0
            angle = 2.0 * math.pi * phase
            return np.array([math.sin(angle), math.cos(angle)]), False
        raise ValueError(f"unsupported source observation term {term.name!r}")

    def _apply_transform(
        self, term: ObservationTermSpec, value: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
        if array.shape != (term.dim,):
            raise ValueError(
                f"source term {term.name!r} produced shape {array.shape}, "
                f"expected ({term.dim},)"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"source term {term.name!r} produced non-finite values"
            )
        scale = term.scale_vector()
        offset = term.offset_vector()
        low_high = term.clip
        if term.scale_first:
            scaled = array * scale
            if low_high is not None:
                scaled = np.clip(scaled, low_high[0], low_high[1])
        else:
            clipped = (
                array
                if low_high is None
                else np.clip(array, low_high[0], low_high[1])
            )
            scaled = clipped * scale
        return scaled + offset

    # ------------------------------------------------------------------
    # Public build
    # ------------------------------------------------------------------
    def build(
        self,
        context: PolicyStepContext,
        *,
        source_prev_action: NDArray[np.float32] | None = None,
    ) -> SourceObservation:
        context.validated(self.target_contract, self.contract.action_dim)
        terms: dict[str, NDArray[np.float64]] = {}
        history_frames: dict[str, list[NDArray[np.float64]]] = {}
        noise_source_terms: list[str] = []
        unnoised_terms: list[str] = []
        for term in self.observations.terms:
            raw, noised = self._term_value(term, context, source_prev_action)
            transformed = self._apply_transform(term, raw)
            history = self._histories[term.name]
            history.update(transformed)
            terms[term.name] = transformed
            history_frames[term.name] = history.snapshot()
            (noise_source_terms if noised else unnoised_terms).append(term.name)

        if self.observations.history_layout == "frame_major":
            length = self.observations.terms[0].history_length
            pieces: list[NDArray[np.float64]] = []
            for frame_index in range(length):
                for term in self.observations.terms:
                    pieces.append(
                        history_frames[term.name][frame_index]
                    )
            vector = np.concatenate(pieces)
        else:
            pieces = []
            for term in self.observations.terms:
                pieces.extend(history_frames[term.name])
            vector = np.concatenate(pieces)

        if vector.shape != (self.observation_dim,):
            raise RuntimeError(
                f"source observation has shape {vector.shape}, expected "
                f"({self.observation_dim},)"
            )
        if not np.all(np.isfinite(vector)):
            raise RuntimeError("source observation contains non-finite values")
        result = SourceObservation(
            vector=np.ascontiguousarray(vector, dtype=np.float32),
            terms=terms,
            history_frames=history_frames,
            noise_source_terms=tuple(noise_source_terms),
            unnoised_terms=tuple(unnoised_terms),
        )
        self._last_source_observation = result
        self.update_count += 1
        return result


__all__ = [
    "PolicyStepContext",
    "SourceObservation",
    "SourceObservationBuilder",
]
