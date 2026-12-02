"""Validated seven-axis evaluation-disturbance configuration.

The axes in ``configs/disturbances/axes_7.yaml`` are evaluation disturbances,
not the five training factors in ``configs/dr``. They are intentionally
config-driven: the injector consumes the validated severity bounds and the
machine-readable mapping block from this module rather than re-declaring
physical mappings in runtime code.

Severity is always expressed in the axis's own physical unit (kg, m/s, ms,
etc.). Every axis has nominal severity ``0.0`` and severity zero is a genuine
no-op.
"""

from __future__ import annotations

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

CANONICAL_AXES: tuple[str, ...] = (
    "friction_scale",
    "payload_mass_kg",
    "push_impulse_mps",
    "actuator_delay_ms",
    "obs_noise_scale",
    "pd_kp_kd_drop",
    "solver_dt_scale",
)

_AXIS_TO_MAPPING_KIND: dict[str, str] = {
    "friction_scale": "friction_multiplier",
    "payload_mass_kg": "payload_mass_com",
    "push_impulse_mps": "velocity_push",
    "actuator_delay_ms": "substep_delay",
    "obs_noise_scale": "gaussian_observation_noise",
    "pd_kp_kd_drop": "pd_gain_scale",
    "solver_dt_scale": "solver_composite",
}

_NOISE_STD_KEYS: tuple[str, ...] = (
    "ang_vel_std",
    "gravity_std",
    "dof_pos_std",
    "dof_vel_std",
)

_DEFAULT_CONFIG_RELATIVE_PATH = (
    Path("configs") / "disturbances" / "axes_7.yaml"
)


class DisturbanceAxisSpec(BaseModel):
    """One validated evaluation-disturbance axis."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    unit: str = Field(min_length=1)
    stress_direction: str = Field(min_length=1)
    severity_min: FiniteFloat = 0.0
    severity_max: FiniteFloat
    nominal_severity: FiniteFloat = 0.0
    quantization: FiniteFloat | None = None
    mapping: dict[str, Any]
    parameters: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if value not in CANONICAL_AXES:
            raise ValueError(
                f"unknown disturbance axis {value!r}; "
                f"expected one of {list(CANONICAL_AXES)}"
            )
        return value

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if not math.isfinite(self.severity_min):
            raise ValueError("severity_min must be finite")
        if not math.isfinite(self.severity_max):
            raise ValueError("severity_max must be finite")
        if self.severity_min < 0.0:
            raise ValueError("severity_min must be non-negative")
        if self.severity_max <= self.severity_min:
            raise ValueError(
                "severity_max must be greater than severity_min; got "
                f"[{self.severity_min}, {self.severity_max}]"
            )
        if self.nominal_severity != 0.0:
            raise ValueError("nominal_severity must be 0.0 for every axis")
        if not (
            self.severity_min <= self.nominal_severity <= self.severity_max
        ):
            raise ValueError("nominal_severity must lie within the severity bounds")
        if self.quantization is not None:
            if not math.isfinite(self.quantization) or self.quantization <= 0.0:
                raise ValueError("quantization must be finite and positive")
        if not isinstance(self.mapping, dict) or not self.mapping:
            raise ValueError("mapping must be a non-empty mapping")
        return self

    def validate_severity(self, severity: float) -> float:
        """Return a finite, in-range severity or raise ``ValueError``."""
        try:
            value = float(severity)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"severity must be numeric, got {severity!r}") from exc
        if not math.isfinite(value):
            raise ValueError(f"severity must be finite, got {value!r}")
        if value < self.severity_min or value > self.severity_max:
            raise ValueError(
                f"severity {value} for axis {self.name!r} is outside "
                f"[{self.severity_min}, {self.severity_max}]"
            )
        return value

    def quantize_severity(self, severity: float) -> float:
        """Validate and quantize a severity, clamping to the configured maximum."""
        value = self.validate_severity(severity)
        if self.quantization is not None:
            quantum = float(self.quantization)
            value = math.floor(value / quantum + 0.5) * quantum
            # Avoid 59.99999999999999 style artefacts at the upper bound.
            value = min(value, float(self.severity_max))
            value = max(value, float(self.severity_min))
        return float(value)


class DisturbanceConfig(BaseModel):
    """Top-level validated seven-axis disturbance configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(min_length=1)
    axes: dict[str, DisturbanceAxisSpec]

    @model_validator(mode="after")
    def _validate_axis_set(self) -> Self:
        if set(self.axes) != set(CANONICAL_AXES):
            missing = [name for name in CANONICAL_AXES if name not in self.axes]
            extra = sorted(set(self.axes) - set(CANONICAL_AXES))
            raise ValueError(
                "disturbance axes must be exactly the seven canonical axes; "
                f"missing={missing}, extra={extra}"
            )
        for name, spec in self.axes.items():
            if spec.name != name:
                raise ValueError(
                    f"axis key {name!r} does not match spec.name {spec.name!r}"
                )
            self._validate_mapping(name, spec)
        return self

    @staticmethod
    def _require_number(
        name: str, mapping: dict[str, Any], key: str, *, positive: bool = False
    ) -> float:
        if key not in mapping:
            raise ValueError(f"axis {name!r} mapping is missing {key!r}")
        value = mapping[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"axis {name!r} mapping {key!r} must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"axis {name!r} mapping {key!r} must be finite")
        if positive and number <= 0.0:
            raise ValueError(f"axis {name!r} mapping {key!r} must be positive")
        return number

    @classmethod
    def _validate_mapping(cls, name: str, spec: DisturbanceAxisSpec) -> None:
        mapping = spec.mapping
        expected_kind = _AXIS_TO_MAPPING_KIND[name]
        if mapping.get("kind") != expected_kind:
            raise ValueError(
                f"axis {name!r} mapping kind must be {expected_kind!r}, "
                f"got {mapping.get('kind')!r}"
            )

        if name == "friction_scale":
            at_zero = cls._require_number(
                name, mapping, "multiplier_at_zero", positive=True
            )
            per_severity = cls._require_number(
                name, mapping, "multiplier_per_severity"
            )
            at_max = at_zero + per_severity * spec.severity_max
            if at_max <= 0.0:
                raise ValueError(
                    "friction multiplier must stay positive over the severity range"
                )
            geoms = spec.parameters.get("target_geoms")
            if not isinstance(geoms, list) or not geoms or not all(
                isinstance(item, str) and item for item in geoms
            ):
                raise ValueError(
                    "friction_scale.parameters.target_geoms must be a non-empty "
                    "list of geom names"
                )
            component = spec.parameters.get("friction_component")
            if (
                isinstance(component, bool)
                or not isinstance(component, int)
                or not 0 <= component <= 2
            ):
                raise ValueError(
                    "friction_scale.parameters.friction_component must be 0, 1, 2"
                )

        elif name == "payload_mass_kg":
            offset = cls._require_number(name, mapping, "mass_offset_kg")
            slope = cls._require_number(name, mapping, "mass_slope_kg_per_unit")
            if abs(offset) > 1e-12:
                raise ValueError("payload mass offset must be zero at severity 0")
            if slope <= 0.0:
                raise ValueError("payload mass slope must be positive")
            for key in ("com_x_m_per_kg", "com_y_m_per_kg", "com_z_m_per_kg"):
                cls._require_number(name, mapping, key)
            target = spec.parameters.get("target_body")
            if not isinstance(target, str) or not target:
                raise ValueError(
                    "payload_mass_kg.parameters.target_body must be a body name"
                )

        elif name == "push_impulse_mps":
            cls._require_number(
                name, mapping, "first_push_sec", positive=True
            )
            cls._require_number(name, mapping, "interval_sec", positive=True)
            frame = spec.parameters.get("direction_frame")
            if not isinstance(frame, str) or not frame:
                raise ValueError(
                    "push_impulse_mps.parameters.direction_frame is required"
                )

        elif name == "actuator_delay_ms":
            cls._require_number(
                name, mapping, "milliseconds_per_substep", positive=True
            )
            if spec.quantization is None:
                raise ValueError("actuator_delay_ms requires quantization")
            if abs(
                float(spec.quantization)
                - float(mapping["milliseconds_per_substep"])
            ) > 1e-12:
                raise ValueError(
                    "actuator_delay_ms quantization must equal "
                    "milliseconds_per_substep"
                )

        elif name == "obs_noise_scale":
            base_std = mapping.get("base_std")
            if not isinstance(base_std, dict):
                raise ValueError("obs_noise_scale.mapping.base_std is required")
            if set(base_std) != set(_NOISE_STD_KEYS):
                raise ValueError(
                    "obs_noise_scale.mapping.base_std must contain exactly "
                    f"{list(_NOISE_STD_KEYS)}"
                )
            for key in _NOISE_STD_KEYS:
                value = cls._require_number(name, base_std, key)
                if value < 0.0:
                    raise ValueError(f"{key} must be non-negative")
            sensor_terms = spec.parameters.get("sensor_terms")
            if not isinstance(sensor_terms, dict) or set(sensor_terms) != {
                "base_ang_vel",
                "projected_gravity",
                "dof_pos",
                "dof_vel",
            }:
                raise ValueError(
                    "obs_noise_scale.parameters.sensor_terms must map the four "
                    "sensor observation terms"
                )
            if set(sensor_terms.values()) != set(_NOISE_STD_KEYS):
                raise ValueError(
                    "obs_noise_scale sensor_terms values must be the four "
                    "configured standard-deviation names"
                )

        elif name == "pd_kp_kd_drop":
            kp_offset = cls._require_number(name, mapping, "kp_offset")
            kp_slope = cls._require_number(name, mapping, "kp_slope")
            kd_offset = cls._require_number(name, mapping, "kd_offset")
            kd_slope = cls._require_number(name, mapping, "kd_slope")
            if kp_offset + kp_slope * spec.severity_max <= 0.0:
                raise ValueError("effective Kp must remain positive")
            if kd_offset + kd_slope * spec.severity_max <= 0.0:
                raise ValueError("effective Kd must remain positive")

        elif name == "solver_dt_scale":
            timestep_offset = cls._require_number(
                name, mapping, "timestep_offset", positive=True
            )
            timestep_slope = cls._require_number(name, mapping, "timestep_slope")
            if timestep_offset != 1.0:
                raise ValueError("solver timestep_offset must be 1.0 at severity 0")
            if timestep_slope <= 0.0:
                raise ValueError("solver timestep_slope must be positive")
            if timestep_offset + timestep_slope * spec.severity_max > 5.0 + 1e-12:
                raise ValueError(
                    "solver timestep scale must stay within 1x .. 5x the "
                    "nominal 1 ms timestep"
                )
            divisor_offset = cls._require_number(
                name, mapping, "iterations_divisor_offset", positive=True
            )
            divisor_slope = cls._require_number(
                name, mapping, "iterations_divisor_slope"
            )
            if divisor_slope < 0.0:
                raise ValueError("iterations_divisor_slope must be non-negative")
            if divisor_offset + divisor_slope * spec.severity_max <= 0.0:
                raise ValueError("solver iteration divisor must stay positive")
            iterations_min = mapping.get("iterations_min")
            if (
                isinstance(iterations_min, bool)
                or not isinstance(iterations_min, int)
                or iterations_min < 1
            ):
                raise ValueError("iterations_min must be a positive integer")
            impratio_offset = cls._require_number(
                name, mapping, "impratio_offset", positive=True
            )
            impratio_slope = cls._require_number(name, mapping, "impratio_slope")
            impratio_min = cls._require_number(
                name, mapping, "impratio_min", positive=True
            )
            if impratio_offset + impratio_slope * spec.severity_max <= 0.0:
                raise ValueError("effective impratio scale must stay positive")
            if impratio_min <= 0.0:
                raise ValueError("impratio_min must be positive")

    @property
    def axis_names(self) -> tuple[str, ...]:
        return CANONICAL_AXES

    def axis(self, name: str) -> DisturbanceAxisSpec:
        try:
            return self.axes[name]
        except KeyError as exc:
            raise KeyError(
                f"unknown disturbance axis {name!r}; "
                f"expected one of {list(CANONICAL_AXES)}"
            ) from exc

    def severity_bounds(self, name: str) -> tuple[float, float]:
        spec = self.axis(name)
        return float(spec.severity_min), float(spec.severity_max)

    def validate_severity(self, name: str, severity: float) -> float:
        return self.axis(name).validate_severity(severity)

    def quantize_severity(self, name: str, severity: float) -> float:
        return self.axis(name).quantize_severity(severity)


class DisturbanceCommand(BaseModel):
    """Validated JSON command accepted on ``/g1/disturbance_cmd``.

    Two forms are accepted::

        {"axis": "friction_scale", "severity": 0.4, "seed": 101}
        {"command": "clear"}

    ``revision`` is optional for user commands and is added by the ROS
    disturbance controller when it relays a validated command downstream.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    command: Literal["apply", "clear"] = "apply"
    axis: str | None = None
    severity: FiniteFloat | None = None
    seed: int = Field(default=0, ge=0)
    revision: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_form(self) -> Self:
        if self.command == "clear":
            if self.axis is not None or self.severity is not None:
                raise ValueError("clear commands must not include axis or severity")
            return self
        if self.axis is None:
            raise ValueError("apply commands require 'axis'")
        if self.severity is None:
            raise ValueError("apply commands require 'severity'")
        if not math.isfinite(float(self.severity)):
            raise ValueError("severity must be finite")
        return self

    @property
    def is_clear(self) -> bool:
        return self.command == "clear"

    def validate_against(self, config: DisturbanceConfig) -> Self:
        if self.is_clear:
            return self
        assert self.axis is not None and self.severity is not None
        try:
            severity = config.validate_severity(self.axis, self.severity)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        if severity != float(self.severity):
            return self.model_copy(update={"severity": severity})
        return self

    def to_relay_payload(self, *, revision: int) -> dict[str, Any]:
        if self.is_clear:
            return {"command": "clear", "revision": int(revision)}
        return {
            "axis": self.axis,
            "severity": float(self.severity if self.severity is not None else 0.0),
            "seed": int(self.seed),
            "revision": int(revision),
        }

    def to_json(self, *, revision: int | None = None) -> str:
        payload: dict[str, Any]
        if revision is None:
            payload = self.model_dump(mode="json", exclude_none=True)
        else:
            payload = self.to_relay_payload(revision=revision)
        return json.dumps(payload, allow_nan=False, separators=(",", ":"))


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value!r} is not allowed")


def parse_disturbance_command(
    raw: str | bytes, config: DisturbanceConfig
) -> DisturbanceCommand:
    """Parse and fully validate one JSON disturbance command.

    Raises ``ValueError`` for malformed JSON, unknown fields, unknown axes,
    non-finite severities, and out-of-range severities.
    """
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="strict")
    elif isinstance(raw, str):
        text = raw
    else:
        raise ValueError("disturbance command must be a JSON string")
    try:
        payload = json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"malformed disturbance command JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("disturbance command must be a JSON object")
    try:
        command = DisturbanceCommand.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"invalid disturbance command: {exc}") from exc
    return command.validate_against(config)


def default_disturbance_config_path() -> Path:
    """Locate the installed axes YAML, falling back to the source tree."""
    override = os.environ.get("G1_DISTURBANCE_CONFIG")
    if override:
        return Path(override).expanduser()

    try:
        from ament_index_python.packages import get_package_share_directory

        installed = (
            Path(get_package_share_directory("g1_sim2sim"))
            / _DEFAULT_CONFIG_RELATIVE_PATH
        )
        if installed.is_file():
            return installed
    except Exception:
        # The disturbance core must also work outside a sourced ROS 2 shell.
        pass

    source = (
        Path(__file__).resolve().parents[2] / _DEFAULT_CONFIG_RELATIVE_PATH
    )
    if source.is_file():
        return source

    raise FileNotFoundError(
        "could not locate g1_sim2sim/configs/disturbances/axes_7.yaml"
    )


def load_disturbance_config(
    path: str | Path | None = None,
) -> DisturbanceConfig:
    """Load and validate a seven-axis disturbance YAML file."""
    config_path = (
        Path(path).expanduser() if path is not None else default_disturbance_config_path()
    )
    with config_path.open("r", encoding="utf-8") as stream:
        payload: Any = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError(
            f"disturbance config {config_path} must contain a YAML mapping"
        )
    try:
        return DisturbanceConfig.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(
            f"invalid disturbance config {config_path}: {exc}"
        ) from exc
