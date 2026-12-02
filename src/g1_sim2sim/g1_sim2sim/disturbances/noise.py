"""Shared seeded Gaussian observation-noise transform.

The same class is used by the Python lockstep episode evaluator and by the ROS
2 ONNX policy node. Noise is applied to a copy of the assembled 78-D
observation, exactly once per policy inference. It never touches simulator
ground-truth state, ``cmd_vel``, or ``prev_action``.

The four sensor observation terms are resolved from the contract observation
layout, so the exact 52-D mask is::

    base_ang_vel      [0:3]    3
    projected_gravity [3:6]    3
    dof_pos           [9:32]  23
    dof_vel           [32:55] 23
                           = 52

Standard deviations are in **scaled observation units**, matching the existing
``MjlabEnvironmentBridge`` training-DR behavior. For example
``ang_vel_std=0.05`` corresponds to 0.2 rad/s in raw physics units because the
contract scales angular velocity by 0.25.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..contract import G1Contract

STD_KEYS: tuple[str, ...] = (
    "ang_vel_std",
    "gravity_std",
    "dof_pos_std",
    "dof_vel_std",
)

SENSOR_TERMS: tuple[tuple[str, str], ...] = (
    ("base_ang_vel", "ang_vel_std"),
    ("projected_gravity", "gravity_std"),
    ("dof_pos", "dof_pos_std"),
    ("dof_vel", "dof_vel_std"),
)


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"noise seed must be an integer, got {seed!r}")
    value = int(seed)
    if value < 0:
        raise ValueError("noise seed must be non-negative")
    return value


class ObservationNoiseModel:
    """Seeded per-feature Gaussian noise for the sensor observation slices."""

    def __init__(
        self,
        contract: G1Contract,
        base_std: Mapping[str, float],
        *,
        seed: int = 0,
        severity: float = 0.0,
    ) -> None:
        self.contract = contract
        self.obs_dim = int(contract.obs_dim)
        missing = [key for key in STD_KEYS if key not in base_std]
        if missing:
            raise ValueError(f"base_std is missing keys: {missing}")
        extra = sorted(set(base_std) - set(STD_KEYS))
        if extra:
            raise ValueError(f"base_std has unknown keys: {extra}")
        self.base_std: dict[str, float] = {}
        for key in STD_KEYS:
            value = float(base_std[key])
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{key} must be finite and non-negative")
            self.base_std[key] = value

        self._slices = {
            term: contract.observation_slices[term] for term, _ in SENSOR_TERMS
        }
        mask = np.zeros(self.obs_dim, dtype=bool)
        for section in self._slices.values():
            mask[section] = True
        self._mask = mask

        self._seed = _validate_seed(seed)
        self._severity = self._validate_severity(severity)
        self._rng = np.random.default_rng(self._seed)
        self.steps_applied = 0
        self.last_draw = np.zeros(self.obs_dim, dtype=np.float32)

    @staticmethod
    def _validate_severity(severity: float) -> float:
        try:
            value = float(severity)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"noise severity must be numeric, got {severity!r}") from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("noise severity must be finite and non-negative")
        return value

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def severity(self) -> float:
        return self._severity

    @property
    def active(self) -> bool:
        return self._severity > 0.0

    @property
    def sensor_mask(self) -> NDArray[np.bool_]:
        return self._mask.copy()

    @property
    def sensor_dim(self) -> int:
        return int(np.count_nonzero(self._mask))

    def effective_std(self) -> dict[str, float]:
        return {
            key: float(self._severity * value)
            for key, value in self.base_std.items()
        }

    def configure(self, severity: float, seed: int) -> None:
        """Set severity/seed and restart the deterministic noise sequence."""
        self._severity = self._validate_severity(severity)
        self._seed = _validate_seed(seed)
        self._rng = np.random.default_rng(self._seed)
        self.steps_applied = 0
        self.last_draw.fill(0.0)

    def reset(self, seed: int | None = None) -> None:
        """Reset RNG state and the inference counter, keeping severity."""
        if seed is not None:
            self._seed = _validate_seed(seed)
        self._rng = np.random.default_rng(self._seed)
        self.steps_applied = 0
        self.last_draw.fill(0.0)

    def deactivate(self) -> None:
        """Keep base standard deviations but disable noise and reset the RNG."""
        self._severity = 0.0
        self._rng = np.random.default_rng(self._seed)
        self.steps_applied = 0
        self.last_draw.fill(0.0)

    def transform(self, observation: ArrayLike) -> NDArray[np.float32]:
        """Return a noised copy of one 78-D observation.

        The input array is never mutated. At severity zero the copy is returned
        without consuming any random numbers.
        """
        array = np.asarray(observation, dtype=np.float32).reshape(-1)
        if array.shape != (self.obs_dim,):
            raise ValueError(
                f"observation must have shape ({self.obs_dim},), got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("observation contains non-finite values")

        output = array.copy()
        self.last_draw.fill(0.0)
        if self._severity <= 0.0:
            return output

        for term, std_key in SENSOR_TERMS:
            std = float(self.base_std[std_key]) * self._severity
            if std <= 0.0:
                continue
            section = self._slices[term]
            noise = self._rng.normal(
                0.0, std, size=section.stop - section.start
            ).astype(np.float32)
            output[section] += noise
            self.last_draw[section] = noise
        self.steps_applied += 1
        return output

    def to_telemetry(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "axis": "obs_noise_scale" if self.active else None,
            "severity": float(self._severity),
            "seed": int(self._seed),
            "sensor_dim": self.sensor_dim,
            "sensor_mask": [int(value) for value in np.flatnonzero(self._mask)],
            "base_std": dict(self.base_std),
            "effective_std": self.effective_std(),
            "noise_space": "scaled_observation_units",
            "steps_applied": int(self.steps_applied),
        }
