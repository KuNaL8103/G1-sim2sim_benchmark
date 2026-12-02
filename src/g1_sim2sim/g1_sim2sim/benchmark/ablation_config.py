"""Validated Task 10 ablation configuration and orchestration profiles.

The profile YAML is a thin scientific orchestration layer over the existing
Task 8 ``EvaluationProtocol``/``SearchConfig`` definitions. It does not
redefine disturbance mappings or statistical tests.
"""

from __future__ import annotations

import copy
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

from ..disturbances.config import CANONICAL_AXES
from .config import (
    EvaluationProtocol,
    ScenarioProfile,
    SearchConfig,
    TrackingThresholds,
    canonical_sha256,
    load_benchmark_config,
)

ABLATION_SCHEMA_VERSION = "1.0"
CANONICAL_VARIANTS: tuple[str, ...] = (
    "baseline_none",
    "full_dr",
    "loo_no_friction",
    "loo_no_mass_com",
    "loo_no_actuator_pd",
    "loo_no_push",
    "loo_no_obs_noise",
)
CANONICAL_FACTORS: tuple[str, ...] = (
    "ground_friction",
    "mass_com",
    "actuator_pd",
    "external_push",
    "observation_noise",
)
DEFAULT_FACTORS: tuple[dict[str, str], ...] = (
    {
        "factor": "ground_friction",
        "loo_variant": "loo_no_friction",
        "primary_axis": "friction_scale",
        "description": "Ground/foot sliding-friction randomization factor.",
    },
    {
        "factor": "mass_com",
        "loo_variant": "loo_no_mass_com",
        "primary_axis": "payload_mass_kg",
        "description": "Torso payload mass and centre-of-mass randomization factor.",
    },
    {
        "factor": "actuator_pd",
        "loo_variant": "loo_no_actuator_pd",
        "primary_axis": "pd_kp_kd_drop",
        "description": "Actuator PD gain and torque randomization factor.",
    },
    {
        "factor": "external_push",
        "loo_variant": "loo_no_push",
        "primary_axis": "push_impulse_mps",
        "description": "Scheduled floating-base push randomization factor.",
    },
    {
        "factor": "observation_noise",
        "loo_variant": "loo_no_obs_noise",
        "primary_axis": "obs_noise_scale",
        "description": "Observation-noise randomization factor.",
    },
)
_ABLATION_RELATIVE_PATH = Path("configs") / "benchmark" / "ablation.yaml"


class PolicySelection(BaseModel):
    """Validated native calibrated-policy selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variants: tuple[str, ...] = CANONICAL_VARIANTS
    policy_seeds: tuple[int, ...] = (101, 202, 303)

    @field_validator("variants")
    @classmethod
    def _validate_variants(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("at least one policy variant is required")
        unknown = sorted(set(value) - set(CANONICAL_VARIANTS))
        if unknown:
            raise ValueError(f"unknown policy variants: {unknown}")
        if len(set(value)) != len(value):
            raise ValueError("duplicate policy variants are not allowed")
        # Canonical ordering keeps execution and display deterministic.
        return tuple(item for item in CANONICAL_VARIANTS if item in value)

    @field_validator("policy_seeds")
    @classmethod
    def _validate_seeds(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value:
            raise ValueError("at least one policy seed is required")
        if any(int(seed) <= 0 for seed in value):
            raise ValueError("policy seeds must be positive integers")
        if len(set(value)) != len(value):
            raise ValueError("duplicate policy seeds are not allowed")
        return tuple(sorted(int(seed) for seed in value))


class FactorMapping(BaseModel):
    """One factor-to-LOO-variant-to-evaluation-axis mapping."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    factor: Literal[
        "ground_friction",
        "mass_com",
        "actuator_pd",
        "external_push",
        "observation_noise",
    ]
    loo_variant: str
    primary_axis: str
    description: str = ""

    @field_validator("loo_variant")
    @classmethod
    def _validate_loo_variant(cls, value: str) -> str:
        if value not in CANONICAL_VARIANTS:
            raise ValueError(f"unknown LOO variant {value!r}")
        if not value.startswith("loo_no_"):
            raise ValueError("factor LOO variant must be a loo_no_* configuration")
        return value

    @field_validator("primary_axis")
    @classmethod
    def _validate_primary_axis(cls, value: str) -> str:
        if value not in CANONICAL_AXES:
            raise ValueError(f"unknown primary disturbance axis {value!r}")
        return value


class ExecutionBudget(BaseModel):
    """Per-invocation execution limits.

    ``None`` means unlimited. Budgets are checked before a new batch/cell; the
    maximum unavoidable overrun is one in-flight batch of at most
    ``max_batch_overrun_episodes`` episodes.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_new_episodes: int | None = Field(default=None, ge=1)
    max_cells: int | None = Field(default=None, ge=1)
    max_wall_time_sec: FiniteFloat | None = Field(default=None, gt=0.0)
    dry_run: bool = False
    stop_after_cell: bool = False
    max_batch_overrun_episodes: int = Field(default=8, ge=1)


class ReportingConfig(BaseModel):
    """Report/figure presentation configuration (not scientific identity)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dpi: int = Field(default=220, ge=100, le=600)
    png: bool = True
    svg: bool = False
    representative_seed: int = Field(default=101, gt=0)
    fall_rate_axes: tuple[str, ...] = (
        "push_impulse_mps",
        "friction_scale",
        "payload_mass_kg",
        "actuator_delay_ms",
    )
    observation_noise_variants: tuple[str, ...] = (
        "full_dr",
        "baseline_none",
        "loo_no_obs_noise",
    )
    nominal_axis_preference: tuple[str, ...] = CANONICAL_AXES
    descriptive_resolution: FiniteFloat = Field(default=0.05, gt=0.0)
    planning_episodes_per_second: FiniteFloat = Field(default=4.18, gt=0.0)

    @field_validator("fall_rate_axes")
    @classmethod
    def _validate_figure_axes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(value) - set(CANONICAL_AXES))
        if unknown:
            raise ValueError(f"unknown fall-rate figure axes: {unknown}")
        return value

    @field_validator("observation_noise_variants")
    @classmethod
    def _validate_figure_variants(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(value) - set(CANONICAL_VARIANTS))
        if unknown:
            raise ValueError(f"unknown observation-noise variants: {unknown}")
        return value


class AblationRunConfig(BaseModel):
    """One fully specified calibrated-family ablation orchestration run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = ABLATION_SCHEMA_VERSION
    run_id_prefix: str = Field(default="g1-task10", min_length=1)
    profile_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    scope: Literal[
        "partial_integration_run",
        "full_exploratory_matrix",
        "full_statistical_matrix",
    ]
    purpose: str = ""
    variants: tuple[str, ...] = CANONICAL_VARIANTS
    policy_seeds: tuple[int, ...] = (101, 202, 303)
    axes: tuple[str, ...] = CANONICAL_AXES
    preset: str = Field(min_length=1)
    n_trials: int = Field(gt=0)
    duration_sec: FiniteFloat = Field(gt=0.0)
    scenario_profile: ScenarioProfile
    master_seed: int = Field(ge=0)
    acceptance_mode: Literal["empirical", "wilson_upper"] = "empirical"
    max_fall_rate: FiniteFloat = Field(ge=0.0, le=1.0)
    confidence: FiniteFloat = Field(gt=0.0, lt=1.0)
    tracking_thresholds: TrackingThresholds | None = None
    search: SearchConfig
    cache_dir: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    resume: bool = True
    include_external_reference: bool = False
    allow_incomplete_report: bool = False
    independent_confirmation_master_seed: int | None = Field(
        default=None, ge=0
    )
    execution_budget: ExecutionBudget = ExecutionBudget()
    reporting: ReportingConfig = ReportingConfig()
    factors: tuple[FactorMapping, ...] = Field(
        default_factory=lambda: tuple(
            FactorMapping.model_validate(item) for item in DEFAULT_FACTORS
        )
    )
    aggregation_methodology: str = ""
    ranking_methodology: str = ""
    notes: str = ""

    @field_validator("variants")
    @classmethod
    def _canonical_variants(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        selection = PolicySelection(variants=value)
        return selection.variants

    @field_validator("policy_seeds")
    @classmethod
    def _canonical_seeds(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        selection = PolicySelection(policy_seeds=value)
        return selection.policy_seeds

    @field_validator("axes")
    @classmethod
    def _canonical_axes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("at least one disturbance axis is required")
        unknown = sorted(set(value) - set(CANONICAL_AXES))
        if unknown:
            raise ValueError(f"unknown disturbance axes: {unknown}")
        if len(set(value)) != len(value):
            raise ValueError("duplicate disturbance axes are not allowed")
        return tuple(item for item in CANONICAL_AXES if item in value)

    @model_validator(mode="after")
    def _validate_factors(self) -> Self:
        names = tuple(item.factor for item in self.factors)
        if names != CANONICAL_FACTORS:
            raise ValueError(
                "factors must contain exactly the five canonical factors in "
                f"order {list(CANONICAL_FACTORS)}, got {list(names)}"
            )
        for factor in self.factors:
            if self.search.tol <= 0.0:
                raise ValueError("search tolerance must be positive")
        return self

    @property
    def planned_cell_count(self) -> int:
        return len(self.variants) * len(self.policy_seeds) * len(self.axes)

    @property
    def aggregated_cell_count(self) -> int:
        return len(self.variants) * len(self.axes)

    @property
    def paired_comparison_count(self) -> int:
        return len(self.factors) * len(self.policy_seeds) * len(self.axes)

    @property
    def screening_episode_workload(self) -> int:
        return self.planned_cell_count * self.search.screening_points * self.n_trials

    @property
    def maximum_episode_workload(self) -> int:
        return self.planned_cell_count * self.search.max_evaluations * self.n_trials

    def evaluation_protocol(self, axis_name: str) -> EvaluationProtocol:
        """Build the task-10 protocol for one axis using Task 8 overrides."""
        if axis_name not in self.axes:
            raise ValueError(f"axis {axis_name!r} is not selected in this profile")
        base = load_benchmark_config(self.preset).protocol
        protocol = base.with_overrides(
            protocol_id=f"task10_{self.profile_id}",
            protocol_version="1.0",
            master_seed=int(self.master_seed),
            n_trials=int(self.n_trials),
            duration_sec=float(self.duration_sec),
            scenario_profile=self.scenario_profile,
            axis_name=str(axis_name),
            severity=0.0,
            max_fall_rate=float(self.max_fall_rate),
            confidence=float(self.confidence),
            acceptance_mode=self.acceptance_mode,
            cache_dir=self.cache_dir,
            tracking_thresholds=self.tracking_thresholds,
            policy_provenance_requirement="calibrated_only",
            independent_confirmation_master_seed=(
                self.independent_confirmation_master_seed
            ),
            notes=self.notes,
        )
        return protocol

    def scientific_payload(self) -> dict[str, Any]:
        """Identity-bearing configuration; excludes paths, budgets, presentation."""
        profile = self.scenario_profile.model_dump(mode="json")
        profile.pop("description", None)
        factors = []
        for factor in self.factors:
            item = factor.model_dump(mode="json")
            item.pop("description", None)
            factors.append(item)
        payload = {
            "schema_version": self.schema_version,
            "profile_id": self.profile_id,
            "scope": self.scope,
            "variants": list(self.variants),
            "policy_seeds": list(self.policy_seeds),
            "axes": list(self.axes),
            "preset": self.preset,
            "n_trials": self.n_trials,
            "duration_sec": float(self.duration_sec),
            "scenario_profile": profile,
            "master_seed": self.master_seed,
            "acceptance_mode": self.acceptance_mode,
            "max_fall_rate": float(self.max_fall_rate),
            "confidence": float(self.confidence),
            "tracking_thresholds": (
                None
                if self.tracking_thresholds is None
                else self.tracking_thresholds.model_dump(mode="json")
            ),
            "search": self.search.model_dump(mode="json"),
            "include_external_reference": self.include_external_reference,
            "independent_confirmation_master_seed": (
                self.independent_confirmation_master_seed
            ),
            "factors": factors,
        }
        return payload

    def scientific_digest(self) -> str:
        return canonical_sha256(self.scientific_payload())

    def with_overrides(self, **updates: Any) -> AblationRunConfig:
        payload = self.model_dump(mode="python")
        payload.update(updates)
        return type(self).model_validate(payload)


def default_ablation_config_path() -> Path:
    """Locate the installed ablation YAML, falling back to the source tree."""
    override = os.environ.get("G1_ABLATION_CONFIG")
    if override:
        return Path(override).expanduser()
    try:
        from ament_index_python.packages import get_package_share_directory

        installed = (
            Path(get_package_share_directory("g1_sim2sim"))
            / _ABLATION_RELATIVE_PATH
        )
        if installed.is_file():
            return installed
    except Exception:
        pass
    source = Path(__file__).resolve().parents[2] / _ABLATION_RELATIVE_PATH
    if source.is_file():
        return source
    raise FileNotFoundError(
        "could not locate g1_sim2sim/configs/benchmark/ablation.yaml"
    )


def _load_yaml(path: str | Path | None = None) -> dict[str, Any]:
    config_path = (
        Path(path).expanduser()
        if path is not None
        else default_ablation_config_path()
    )
    with config_path.open("r", encoding="utf-8") as stream:
        payload: Any = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"ablation config {config_path} must be a YAML mapping")
    return payload


def ablation_profile_names(path: str | Path | None = None) -> tuple[str, ...]:
    payload = _load_yaml(path)
    profiles = payload.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("ablation config has no profiles mapping")
    return tuple(sorted(str(name) for name in profiles))


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if (
            isinstance(value, dict)
            and isinstance(merged.get(key), dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_ablation_profile(
    profile: str = "full_exploratory",
    path: str | Path | None = None,
) -> AblationRunConfig:
    payload = _load_yaml(path)
    profiles = payload.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("ablation config has no profiles mapping")
    if profile not in profiles:
        raise ValueError(
            f"unknown ablation profile {profile!r}; "
            f"expected one of {sorted(profiles)}"
        )
    defaults = payload.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise ValueError("ablation defaults must be a mapping")
    raw = _deep_merge(defaults, dict(profiles[profile]))
    raw["profile_id"] = profile
    raw.setdefault("run_id_prefix", payload.get("run_id_prefix", "g1-task10"))
    raw.setdefault("schema_version", payload.get("schema_version", ABLATION_SCHEMA_VERSION))
    raw["factors"] = payload.get("factors", list(DEFAULT_FACTORS))
    try:
        return AblationRunConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(
            f"invalid ablation profile {profile!r}: {exc}"
        ) from exc
