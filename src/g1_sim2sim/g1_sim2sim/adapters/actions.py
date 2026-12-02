"""Source-native action to canonical target-action translation.

The target simulator interprets a canonical raw action as

``q_target = q_default_target + action_scale_target * action_target``.

An external position-target policy may use a different default pose and
per-joint action scales. The adapter reconstructs the native desired joint
position first, maps it into the target joint order and sign convention, and
only then computes the equivalent canonical raw action. Reordering the source
raw action alone is not a valid conversion when those quantities differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..contract import G1Contract
from .contract import ExternalPolicyContract
from .mapping import JointMapping


def _vector(name: str, value: ArrayLike, length: int) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


@dataclass(slots=True)
class ActionConversion:
    """One source-to-target action conversion with diagnostic intermediates."""

    source_action: NDArray[np.float64]
    clipped_source_action: NDArray[np.float64]
    source_desired_positions: NDArray[np.float64]
    target_desired_positions: NDArray[np.float64]
    target_action: NDArray[np.float32]
    target_action_positions: NDArray[np.float64]
    clipped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_action": self.source_action.tolist(),
            "clipped_source_action": self.clipped_source_action.tolist(),
            "source_desired_positions": self.source_desired_positions.tolist(),
            "target_desired_positions": self.target_desired_positions.tolist(),
            "target_action": self.target_action.tolist(),
            "target_action_positions": self.target_action_positions.tolist(),
            "clipped": bool(self.clipped),
        }


class SourceActionConverter:
    """Convert verified position-target source actions to canonical actions."""

    def __init__(
        self,
        contract: ExternalPolicyContract,
        target_contract: G1Contract,
        mapping: JointMapping,
    ) -> None:
        self.contract = contract
        self.target_contract = target_contract
        self.mapping = mapping
        if contract.action.semantics != "position_target":
            raise ValueError(
                f"action semantics {contract.action.semantics!r} are not "
                "supported; only position-target actions can be translated to "
                "the target PD actuator"
            )
        if contract.robot.action_joint_names != contract.robot.source_joint_names:
            raise ValueError(
                "source action roster must equal the source joint roster; a "
                "partial source action contract has no defined source behavior "
                "for the remaining source joints"
            )
        self._action_roster_indices = [
            contract.robot.source_index(name)
            for name in contract.robot.action_joint_names
        ]
        self._source_q_default = contract.robot.source_q_default_for_actions()
        self._source_action_scale = (
            contract.robot.source_action_scale_for_actions()
        )
        self._target_q_default = target_contract.q_default
        self._target_action_scale = float(target_contract.action_scale)
        self._controlled_mask = mapping.controlled_target_mask
        self._clip = contract.action.clip

    def clip_source_action(self, action: ArrayLike) -> tuple[NDArray[np.float64], bool]:
        array = _vector("source_action", action, self.contract.action_dim)
        if self._clip is None:
            return array.copy(), False
        clipped = np.clip(array, float(self._clip[0]), float(self._clip[1]))
        return clipped, not np.array_equal(clipped, array)

    def source_to_target_positions(
        self, action: ArrayLike, *, apply_clip: bool = True
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
        """Return source desired positions and canonical target positions."""
        raw = _vector("source_action", action, self.contract.action_dim)
        clipped, was_clipped = (
            self.clip_source_action(raw) if apply_clip else (raw.copy(), False)
        )
        source_positions = self._source_q_default + self._source_action_scale * clipped
        source_roster = np.zeros(len(self.contract.robot.source_joint_names))
        source_roster[self._action_roster_indices] = source_positions
        target_positions = self.mapping.source_positions_to_target(source_roster)
        # Target joints that the source does not control are explicitly held at
        # the target default pose (canonical action 0).
        target_positions[~self._controlled_mask] = self._target_q_default[
            ~self._controlled_mask
        ]
        return source_positions, target_positions, was_clipped

    def target_positions_to_target_action(
        self, target_positions: ArrayLike
    ) -> NDArray[np.float32]:
        positions = _vector(
            "target_positions", target_positions, self.target_contract.num_joints
        )
        action = (positions - self._target_q_default) / self._target_action_scale
        if not np.all(np.isfinite(action)):
            raise ValueError("converted target action contains non-finite values")
        return action.astype(np.float32)

    def target_action_to_target_positions(
        self, target_action: ArrayLike
    ) -> NDArray[np.float64]:
        action = _vector(
            "target_action", target_action, self.target_contract.num_joints
        )
        return self._target_q_default + self._target_action_scale * action

    def convert(self, action: ArrayLike) -> ActionConversion:
        raw = _vector("source_action", action, self.contract.action_dim)
        clipped, was_clipped = self.clip_source_action(raw)
        source_positions, target_positions, _ = self.source_to_target_positions(
            raw, apply_clip=True
        )
        target_action = self.target_positions_to_target_action(target_positions)
        reconstructed = self.target_action_to_target_positions(target_action)
        return ActionConversion(
            source_action=raw,
            clipped_source_action=clipped,
            source_desired_positions=source_positions,
            target_desired_positions=target_positions,
            target_action=target_action,
            target_action_positions=reconstructed,
            clipped=was_clipped,
        )

    def previous_action_value(self, action: ArrayLike) -> NDArray[np.float32]:
        """Return the value the source prev_action observation should store."""
        raw = _vector("source_action", action, self.contract.action_dim)
        if self.contract.action.clip_before_prev_action and self._clip is not None:
            raw = np.clip(raw, float(self._clip[0]), float(self._clip[1]))
        return raw.astype(np.float32)


__all__ = ["ActionConversion", "SourceActionConverter"]
