"""Minimal shared policy-runner protocol for native and external policies.

The protocol is intentionally small. It describes only the behavior the
lockstep evaluator and ROS 2 policy node need in order to treat a native
:class:`~g1_sim2sim.inference.onnx_runner.OnnxPolicyRunner` and an external
policy adapter interchangeably. It is not a replacement for either concrete
implementation.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class PolicyRunnerProtocol(Protocol):
    """Common capabilities of a policy inference runner."""

    @property
    def policy_id(self) -> str:
        """Stable policy identifier used in results and cache identity."""

    @property
    def onnx_path(self) -> Any:
        """Path to the ONNX artifact."""

    @property
    def requires_step_context(self) -> bool:
        """Whether the runner needs raw physical state beyond the 78-D vector."""

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Run one policy step from the canonical 78-D observation."""

    def reset_episode(self, **kwargs: Any) -> None:
        """Clear all episode-scoped inference state."""

    def get_policy_metadata(self) -> dict[str, Any]:
        """Return provenance and compatibility metadata."""


__all__ = ["PolicyRunnerProtocol"]
