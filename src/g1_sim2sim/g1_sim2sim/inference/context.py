"""Raw physical-state context passed to an external policy observer.

This module is deliberately neutral: it does not import ROS, MuJoCo, ONNX
Runtime, or the adapter package. The lockstep evaluator, ROS policy node, and
external adapter all construct the same typed context.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..contract import G1Contract


def _validated_vector(
    name: str, value: ArrayLike | None, length: int, *, required: bool = True
) -> NDArray[np.float64] | None:
    if value is None:
        if required:
            raise ValueError(f"{name} is required for this source observation")
        return None
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array.copy()


@dataclass(slots=True)
class PolicyStepContext:
    """One control-step view of physical state for an external policy.

    ``canonical_observation`` may be the noisy 78-D vector supplied to a native
    policy. It is the authoritative source for the four sensor terms shared with
    the target contract. Raw fields are required only when the source contract
    declares terms that are absent from the canonical observation.
    """

    canonical_observation: NDArray[np.float32] | None = None
    clean_canonical_observation: NDArray[np.float32] | None = None
    cmd_vel: NDArray[np.float64] | None = None
    joint_pos: NDArray[np.float64] | None = None
    joint_vel: NDArray[np.float64] | None = None
    base_quat_wxyz: NDArray[np.float64] | None = None
    base_lin_vel_body: NDArray[np.float64] | None = None
    base_ang_vel_body: NDArray[np.float64] | None = None
    projected_gravity: NDArray[np.float64] | None = None
    sim_time: float | None = None
    source_prev_action: NDArray[np.float32] | None = None
    target_prev_action: NDArray[np.float32] | None = None
    noise_active: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_canonical_observation(
        cls,
        observation: ArrayLike,
        *,
        cmd_vel: ArrayLike | None = None,
    ) -> "PolicyStepContext":
        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        return cls(
            canonical_observation=obs,
            cmd_vel=(
                None
                if cmd_vel is None
                else np.asarray(cmd_vel, dtype=np.float64).reshape(-1)
            ),
        )

    @classmethod
    def from_sim_state(
        cls,
        state: Any,
        *,
        cmd_vel: ArrayLike,
        canonical_observation: ArrayLike,
        clean_canonical_observation: ArrayLike | None = None,
        noise_active: bool = False,
        source_prev_action: ArrayLike | None = None,
    ) -> "PolicyStepContext":
        return cls(
            canonical_observation=np.asarray(
                canonical_observation, dtype=np.float32
            ).reshape(-1),
            clean_canonical_observation=(
                None
                if clean_canonical_observation is None
                else np.asarray(clean_canonical_observation, dtype=np.float32).reshape(
                    -1
                )
            ),
            cmd_vel=np.asarray(cmd_vel, dtype=np.float64).reshape(-1),
            joint_pos=np.asarray(state.joint_pos, dtype=np.float64).reshape(-1),
            joint_vel=np.asarray(state.joint_vel, dtype=np.float64).reshape(-1),
            base_quat_wxyz=np.asarray(
                state.pelvis_quat_wxyz, dtype=np.float64
            ).reshape(-1),
            base_lin_vel_body=np.asarray(
                state.base_lin_vel_body, dtype=np.float64
            ).reshape(-1),
            base_ang_vel_body=np.asarray(
                state.base_ang_vel_body, dtype=np.float64
            ).reshape(-1),
            projected_gravity=np.asarray(
                state.projected_gravity, dtype=np.float64
            ).reshape(-1),
            sim_time=float(state.sim_time),
            source_prev_action=(
                None
                if source_prev_action is None
                else np.asarray(source_prev_action, dtype=np.float32).reshape(-1)
            ),
            noise_active=bool(noise_active),
        )

    def validated(
        self, target_contract: G1Contract, action_dim: int
    ) -> "PolicyStepContext":
        n = target_contract.num_joints
        if self.canonical_observation is not None:
            obs = np.asarray(self.canonical_observation, dtype=np.float32).reshape(-1)
            if obs.shape != (target_contract.obs_dim,):
                raise ValueError(
                    "canonical_observation must have shape "
                    f"({target_contract.obs_dim},), got {obs.shape}"
                )
            if not np.all(np.isfinite(obs)):
                raise ValueError("canonical_observation contains non-finite values")
            self.canonical_observation = obs.copy()
        if self.clean_canonical_observation is not None:
            clean = np.asarray(
                self.clean_canonical_observation, dtype=np.float32
            ).reshape(-1)
            if clean.shape != (target_contract.obs_dim,):
                raise ValueError("clean_canonical_observation has the wrong shape")
            self.clean_canonical_observation = clean.copy()
        self.cmd_vel = _validated_vector("cmd_vel", self.cmd_vel, 3, required=False)
        self.joint_pos = _validated_vector(
            "joint_pos", self.joint_pos, n, required=False
        )
        self.joint_vel = _validated_vector(
            "joint_vel", self.joint_vel, n, required=False
        )
        self.base_quat_wxyz = _validated_vector(
            "base_quat_wxyz", self.base_quat_wxyz, 4, required=False
        )
        if self.base_quat_wxyz is not None:
            norm = float(np.linalg.norm(self.base_quat_wxyz))
            if norm < 1e-12:
                raise ValueError("base_quat_wxyz must have non-zero norm")
            self.base_quat_wxyz = self.base_quat_wxyz / norm
        self.base_lin_vel_body = _validated_vector(
            "base_lin_vel_body", self.base_lin_vel_body, 3, required=False
        )
        self.base_ang_vel_body = _validated_vector(
            "base_ang_vel_body", self.base_ang_vel_body, 3, required=False
        )
        self.projected_gravity = _validated_vector(
            "projected_gravity", self.projected_gravity, 3, required=False
        )
        if self.sim_time is not None:
            sim_time = float(self.sim_time)
            if not math.isfinite(sim_time) or sim_time < 0.0:
                raise ValueError("sim_time must be finite and non-negative")
            self.sim_time = sim_time
        self.source_prev_action = _validated_vector(
            "source_prev_action",
            self.source_prev_action,
            action_dim,
            required=False,
        )
        self.target_prev_action = _validated_vector(
            "target_prev_action",
            self.target_prev_action,
            target_contract.num_joints,
            required=False,
        )
        return self


__all__ = ["PolicyStepContext"]
