"""Validated evaluation protocol and benchmark preset schema.

Task 8 uses physical disturbance severities from
``configs/disturbances/axes_7.yaml``. The presets in
``configs/benchmark/default.yaml`` define scenario sampling, trial budgets,
acceptance criteria, and search budgets. They are deliberately separate from
the Task 7 disturbance mappings.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    field_validator,
    model_validator,
)

from ..disturbances.config import (
    CANONICAL_AXES,
    DisturbanceAxisSpec,
    DisturbanceConfig,
    load_disturbance_config,
)

BENCHMARK_SCHEMA_VERSION = "1.0"
CONTROL_PERIOD_SEC = 0.02
_TASK6_CMD_LOWER = (-1.0, -0.6, -1.5)
_TASK6_CMD_UPPER = (1.5, 0.6, 1.5)
_BENCHMARK_RELATIVE_PATH = Path("configs") / "benchmark" / "default.yaml"


def canonical_json(payload: Any) -> str:
    """Canonical deterministic JSON used by all benchmark digests."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _validate_pair(
    name: str, pair: tuple[float, float], *, lower: float, upper: float
) -> tuple[float, float]:
    low, high = float(pair[0]), float(pair[1])
    if not math.isfinite(low) or not math.isfinite(high):
        raise ValueError(f"{name} bounds must be finite")
    if low > high:
        raise ValueError(f"{name} bounds must satisfy low <= high")
    if low < lower or high > upper:
        raise ValueError(
            f"{name} bounds [{low}, {high}] must lie within the Task 6 "
            f"command limits [{lower}, {upper}]"
        )
    return low, high


class CommandBounds(BaseModel):
    """Inclusive per-axis command sampling bounds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vx: tuple[float, float]
    vy: tuple[float, float] = (0.0, 0.0)
    wz: tuple[float, float] = (0.0, 0.0)

    @field_validator("vx")
    @classmethod
    def _validate_vx(cls, value: tuple[float, float]) -> tuple[float, float]:
        return _validate_pair(
            "vx", value, lower=_TASK6_CMD_LOWER[0], upper=_TASK6_CMD_UPPER[0]
        )

    @field_validator("vy")
    @classmethod
    def _validate_vy(cls, value: tuple[float, float]) -> tuple[float, float]:
        return _validate_pair(
            "vy", value, lower=_TASK6_CMD_LOWER[1], upper=_TASK6_CMD_UPPER[1]
        )

    @field_validator("wz")
    @classmethod
    def _validate_wz(cls, value: tuple[float, float]) -> tuple[float, float]:
        return _validate_pair(
            "wz", value, lower=_TASK6_CMD_LOWER[2], upper=_TASK6_CMD_UPPER[2]
        )


class ScenarioProfile(BaseModel):
    """Declared command/initial-state sampling protocol.

    Only the nominal MJCF home initial state is supported. Random initial-state
    perturbations are intentionally not implemented until their physical
    meaning and reset semantics are validated.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Literal["fixed_forward", "sampled_forward", "sampled_multi_axis"]
    fixed_command: tuple[FiniteFloat, FiniteFloat, FiniteFloat] | None = None
    command_bounds: CommandBounds | None = None
    initial_state_strategy: Literal["nominal"] = "nominal"
    description: str = ""

    @model_validator(mode="after")
    def _validate_profile(self) -> Self:
        if self.name == "fixed_forward":
            if self.fixed_command is None:
                raise ValueError("fixed_forward requires fixed_command")
            command = tuple(float(value) for value in self.fixed_command)
            for index, value in enumerate(command):
                if value < _TASK6_CMD_LOWER[index] or value > _TASK6_CMD_UPPER[index]:
                    raise ValueError(
                        "fixed_command must lie within the Task 6 command limits"
                    )
            if self.command_bounds is not None:
                raise ValueError(
                    "fixed_forward must not also declare command_bounds"
                )
            return self

        if self.command_bounds is None:
            raise ValueError(f"{self.name} requires command_bounds")
        if self.fixed_command is not None:
            raise ValueError(f"{self.name} must not declare fixed_command")
        if self.name == "sampled_forward":
            if self.command_bounds.vy != (0.0, 0.0):
                raise ValueError("sampled_forward must keep vy bounds at 0")
            if self.command_bounds.wz != (0.0, 0.0):
                raise ValueError("sampled_forward must keep wz bounds at 0")
            if self.command_bounds.vx[0] < 0.0:
                raise ValueError("sampled_forward vx bounds must be non-negative")
        return self

    @property
    def is_sampled(self) -> bool:
        return self.name != "fixed_forward"


class TrackingThresholds(BaseModel):
    """Separate per-axis locomotion tracking qualification thresholds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_vx_rmse: FiniteFloat = Field(gt=0.0)
    max_vy_rmse: FiniteFloat = Field(gt=0.0)
    max_wz_rmse: FiniteFloat = Field(gt=0.0)
    description: str = ""


class EvaluationProtocol(BaseModel):
    """One fully specified statistical evaluation protocol."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_id: str = Field(min_length=1)
    protocol_version: str = Field(min_length=1)
    master_seed: int = Field(ge=0)
    n_trials: int = Field(gt=0)
    duration_sec: FiniteFloat = Field(gt=0.0)
    scenario_profile: ScenarioProfile
    axis_name: str
    severity: FiniteFloat = Field(ge=0.0)
    max_fall_rate: FiniteFloat = Field(ge=0.0, le=1.0)
    confidence: FiniteFloat = Field(gt=0.0, lt=1.0)
    acceptance_mode: Literal["empirical", "wilson_upper"] = "empirical"
    cache_dir: str = Field(min_length=1)
    tracking_thresholds: TrackingThresholds | None = None
    policy_provenance_requirement: Literal[
        "any", "calibrated_only", "non_calibrated_only"
    ] = "any"
    independent_confirmation_master_seed: int | None = Field(
        default=None, ge=0
    )
    notes: str = ""

    @field_validator("axis_name")
    @classmethod
    def _validate_axis_name(cls, value: str) -> str:
        if value not in CANONICAL_AXES:
            raise ValueError(
                f"unknown disturbance axis {value!r}; "
                f"expected one of {list(CANONICAL_AXES)}"
            )
        return value

    @model_validator(mode="after")
    def _validate_protocol(self) -> Self:
        if not math.isfinite(float(self.duration_sec)):
            raise ValueError("duration_sec must be finite")
        if self.duration_sec < CONTROL_PERIOD_SEC:
            raise ValueError(
                "duration_sec must be at least one nominal 20 ms control interval"
            )
        return self

    def effective_duration(self, control_dt: float = CONTROL_PERIOD_SEC) -> float:
        """Smallest whole control-interval duration covering the request."""
        control = float(control_dt)
        if not math.isfinite(control) or control <= 0.0:
            raise ValueError("control_dt must be finite and positive")
        steps = max(1, int(math.ceil(self.duration_sec / control - 1e-9)))
        return float(steps * control)

    def effective_severity(self, axis_spec: DisturbanceAxisSpec) -> float:
        return float(axis_spec.quantize_severity(self.severity))

    def validate_against(self, disturbance_config: DisturbanceConfig) -> Self:
        spec = disturbance_config.axis(self.axis_name)
        spec.validate_severity(self.severity)
        return self

    def with_overrides(self, **updates: Any) -> Self:
        payload = self.model_dump(mode="python")
        payload.update(updates)
        return type(self).model_validate(payload)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


class SearchConfig(BaseModel):
    """Grid-screening and bisection budget."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    screening_points: int = Field(ge=2)
    tol: FiniteFloat = Field(gt=0.0, le=1.0)
    max_iterations: int = Field(ge=0)
    max_evaluations: int = Field(ge=1)
    refine_non_monotonic: bool = False
    confirmation_master_seed: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_budget(self) -> Self:
        if self.screening_points > self.max_evaluations:
            raise ValueError(
                "screening_points cannot exceed max_evaluations"
            )
        return self


class BenchmarkConfig(BaseModel):
    """A named preset combining protocol, search, and disturbance config."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = BENCHMARK_SCHEMA_VERSION
    preset: str = Field(min_length=1)
    description: str = ""
    statistical_disclaimer: str = ""
    protocol: EvaluationProtocol
    search: SearchConfig
    disturbance_config_path: str | None = None

    @model_validator(mode="after")
    def _validate_against_disturbance_config(self) -> Self:
        config = load_disturbance_config(self.disturbance_config_path or None)
        spec = config.axis(self.protocol.axis_name)
        spec.validate_severity(self.protocol.severity)
        return self

    def disturbance_config(self) -> DisturbanceConfig:
        return load_disturbance_config(self.disturbance_config_path or None)

    def axis_spec(self) -> DisturbanceAxisSpec:
        return self.disturbance_config().axis(self.protocol.axis_name)

    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


def default_benchmark_config_path() -> Path:
    """Locate the installed benchmark YAML, falling back to the source tree."""
    override = os.environ.get("G1_BENCHMARK_CONFIG")
    if override:
        return Path(override).expanduser()

    try:
        from ament_index_python.packages import get_package_share_directory

        installed = (
            Path(get_package_share_directory("g1_sim2sim"))
            / _BENCHMARK_RELATIVE_PATH
        )
        if installed.is_file():
            return installed
    except Exception:
        pass

    source = Path(__file__).resolve().parents[2] / _BENCHMARK_RELATIVE_PATH
    if source.is_file():
        return source

    raise FileNotFoundError(
        "could not locate g1_sim2sim/configs/benchmark/default.yaml"
    )


def load_benchmark_payload(path: str | Path | None = None) -> dict[str, Any]:
    config_path = (
        Path(path).expanduser()
        if path is not None
        else default_benchmark_config_path()
    )
    with config_path.open("r", encoding="utf-8") as stream:
        payload: Any = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError(
            f"benchmark config {config_path} must contain a YAML mapping"
        )
    presets = payload.get("presets")
    if not isinstance(presets, dict) or not presets:
        raise ValueError(f"benchmark config {config_path} has no presets mapping")
    payload["_config_path"] = str(config_path)
    return payload


def benchmark_preset_names(path: str | Path | None = None) -> tuple[str, ...]:
    payload = load_benchmark_payload(path)
    return tuple(sorted(payload["presets"]))


def load_benchmark_config(
    preset: str = "development",
    path: str | Path | None = None,
) -> BenchmarkConfig:
    payload = load_benchmark_payload(path)
    presets = payload["presets"]
    if preset not in presets:
        raise ValueError(
            f"unknown benchmark preset {preset!r}; "
            f"expected one of {sorted(presets)}"
        )
    raw = dict(presets[preset])
    raw["preset"] = preset
    raw.setdefault("schema_version", payload.get("schema_version", BENCHMARK_SCHEMA_VERSION))
    try:
        return BenchmarkConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(
            f"invalid benchmark preset {preset!r}: {exc}"
        ) from exc
