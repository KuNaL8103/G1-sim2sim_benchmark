"""Pydantic schema for the canonical five-factor LOO domain randomization set."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    model_validator,
)

FACTOR_NAMES: tuple[str, ...] = (
    "friction",
    "mass_com",
    "actuator_pd",
    "push",
    "obs_noise",
)

DEFAULT_VARIANT_NAMES: tuple[str, ...] = (
    "baseline_none",
    "full_dr",
    "loo_no_friction",
    "loo_no_mass_com",
    "loo_no_actuator_pd",
    "loo_no_push",
    "loo_no_obs_noise",
)

_FACTOR_TO_LOO_VARIANT = {
    "friction": "loo_no_friction",
    "mass_com": "loo_no_mass_com",
    "actuator_pd": "loo_no_actuator_pd",
    "push": "loo_no_push",
    "obs_noise": "loo_no_obs_noise",
}


class DRFactorSpec(BaseModel):
    """Base factor switch shared by every randomization factor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True


def _validate_ordered_range(
    name: str, bounds: tuple[float, float]
) -> tuple[float, float]:
    if bounds[0] > bounds[1]:
        raise ValueError(f"{name} must satisfy low <= high, got {bounds}")
    return bounds


def _validate_positive_range(
    name: str, bounds: tuple[float, float]
) -> tuple[float, float]:
    _validate_ordered_range(name, bounds)
    if bounds[0] <= 0.0 or bounds[1] <= 0.0:
        raise ValueError(f"{name} bounds must be strictly positive, got {bounds}")
    return bounds


class FrictionDRSpec(DRFactorSpec):
    scale_range: tuple[float, float] = (0.4, 1.6)

    @model_validator(mode="after")
    def _validate_ranges(self) -> FrictionDRSpec:
        _validate_positive_range("friction.scale_range", self.scale_range)
        return self


class MassComDRSpec(DRFactorSpec):
    torso_mass_delta_kg: tuple[float, float] = (-2.0, 4.0)
    com_offset_m: tuple[float, float] = (-0.05, 0.05)

    @model_validator(mode="after")
    def _validate_ranges(self) -> MassComDRSpec:
        _validate_ordered_range(
            "mass_com.torso_mass_delta_kg", self.torso_mass_delta_kg
        )
        _validate_ordered_range("mass_com.com_offset_m", self.com_offset_m)
        return self


class ActuatorPDDRSpec(DRFactorSpec):
    kp_scale_range: tuple[float, float] = (0.80, 1.20)
    kd_scale_range: tuple[float, float] = (0.80, 1.20)
    torque_scale_range: tuple[float, float] = (0.85, 1.15)

    @model_validator(mode="after")
    def _validate_ranges(self) -> ActuatorPDDRSpec:
        _validate_positive_range("actuator_pd.kp_scale_range", self.kp_scale_range)
        _validate_positive_range("actuator_pd.kd_scale_range", self.kd_scale_range)
        _validate_positive_range(
            "actuator_pd.torque_scale_range", self.torque_scale_range
        )
        return self


class PushDRSpec(DRFactorSpec):
    impulse_xy_mps: tuple[float, float] = (0.0, 0.8)
    interval_sec: PositiveFloat = 2.0

    @model_validator(mode="after")
    def _validate_ranges(self) -> PushDRSpec:
        _validate_ordered_range("push.impulse_xy_mps", self.impulse_xy_mps)
        if self.impulse_xy_mps[0] < 0.0:
            raise ValueError(
                "push.impulse_xy_mps bounds must be non-negative, "
                f"got {self.impulse_xy_mps}"
            )
        return self


class ObsNoiseDRSpec(DRFactorSpec):
    noise_level_scale: PositiveFloat = 1.0
    ang_vel_std: float = Field(default=0.05, ge=0.0)
    gravity_std: float = Field(default=0.02, ge=0.0)
    dof_pos_std: float = Field(default=0.01, ge=0.0)
    dof_vel_std: float = Field(default=0.05, ge=0.0)


class DRVariantConfig(BaseModel):
    """One of the seven training config variants."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    friction: FrictionDRSpec = Field(default_factory=FrictionDRSpec)
    mass_com: MassComDRSpec = Field(default_factory=MassComDRSpec)
    actuator_pd: ActuatorPDDRSpec = Field(default_factory=ActuatorPDDRSpec)
    push: PushDRSpec = Field(default_factory=PushDRSpec)
    obs_noise: ObsNoiseDRSpec = Field(default_factory=ObsNoiseDRSpec)

    @property
    def active_factors(self) -> tuple[str, ...]:
        return tuple(name for name in FACTOR_NAMES if getattr(self, name).enabled)

    @property
    def active_factor_count(self) -> int:
        return len(self.active_factors)

    def factor_enabled(self, name: str) -> bool:
        if name not in FACTOR_NAMES:
            raise KeyError(f"unknown DR factor {name!r}")
        return bool(getattr(self, name).enabled)

    def factor(self, name: str) -> DRFactorSpec:
        if name not in FACTOR_NAMES:
            raise KeyError(f"unknown DR factor {name!r}")
        return getattr(self, name)

    def disabled_factors(self) -> tuple[str, ...]:
        return tuple(name for name in FACTOR_NAMES if not getattr(self, name).enabled)

    def expected_loo_variant(self) -> str:
        """Return the LOO variant name for the single disabled factor."""
        disabled = self.disabled_factors()
        if len(disabled) == 1:
            return _FACTOR_TO_LOO_VARIANT[disabled[0]]
        return "full_dr" if not disabled else "custom"


def default_dr_config_dir() -> Path:
    """Locate the installed DR config directory, falling back to the source tree."""
    override = os.environ.get("G1_DR_CONFIG_DIR")
    if override:
        return Path(override).expanduser()

    try:
        from ament_index_python.packages import get_package_share_directory

        installed = Path(get_package_share_directory("g1_sim2sim")) / "configs" / "dr"
        if installed.is_dir():
            return installed
    except Exception:
        pass

    source = Path(__file__).resolve().parents[2] / "configs" / "dr"
    if source.is_dir():
        return source
    raise FileNotFoundError("could not locate g1_sim2sim/configs/dr")


def load_dr_variant(path: str | Path) -> DRVariantConfig:
    """Load and validate one DR YAML file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        payload: Any = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"DR config {config_path} must contain a YAML mapping")
    return DRVariantConfig.model_validate(payload)


def load_dr_variants(
    directory: str | Path | None = None,
) -> dict[str, DRVariantConfig]:
    """Load every ``*.yaml`` DR variant, keyed by file stem."""
    config_dir = Path(directory) if directory is not None else default_dr_config_dir()
    variants: dict[str, DRVariantConfig] = {}
    for path in sorted(config_dir.glob("*.yaml")):
        variants[path.stem] = load_dr_variant(path)
    if not variants:
        raise FileNotFoundError(f"no DR YAML files found in {config_dir}")
    return variants


def load_named_variant(
    name: str, directory: str | Path | None = None
) -> DRVariantConfig:
    """Load ``<name>.yaml`` from the DR config directory."""
    config_dir = Path(directory) if directory is not None else default_dr_config_dir()
    path = config_dir / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"DR variant {name!r} not found at {path}")
    return load_dr_variant(path)
