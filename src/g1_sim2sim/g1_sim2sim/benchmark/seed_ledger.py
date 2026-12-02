"""Deterministic experimental seed ledger.

Seeds are derived with SHA-256 over canonical, domain-separated inputs. The
ledger is independent of mutable global RNG state: exporting it and reloading it
reproduces exactly the same commands and disturbance realizations in another
process.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Sequence, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..disturbances.config import DisturbanceAxisSpec, CANONICAL_AXES
from .config import (
    EvaluationProtocol,
    ScenarioProfile,
    canonical_json,
    canonical_sha256,
)

STOCHASTIC_AXES: tuple[str, ...] = ("push_impulse_mps", "obs_noise_scale")
SEED_LEDGER_VERSION = "1.0"
_SEED_MASK = (1 << 63) - 1


def derive_seed(
    domain: str,
    *,
    master_seed: int,
    protocol_id: str,
    protocol_version: str,
    scenario_profile: str,
    trial_index: int,
    axis_name: str | None = None,
) -> int:
    """Derive one fixed-width non-negative integer seed."""
    if not domain:
        raise ValueError("seed derivation domain must be non-empty")
    if master_seed < 0 or trial_index < 0:
        raise ValueError("master_seed and trial_index must be non-negative")
    payload: dict[str, Any] = {
        "domain": domain,
        "master_seed": int(master_seed),
        "protocol_id": str(protocol_id),
        "protocol_version": str(protocol_version),
        "scenario_profile": str(scenario_profile),
        "trial_index": int(trial_index),
    }
    if axis_name is not None:
        payload["axis_name"] = str(axis_name)
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & _SEED_MASK


def _sample_command(
    profile: ScenarioProfile, seed: int
) -> tuple[float, float, float]:
    if profile.name == "fixed_forward":
        assert profile.fixed_command is not None
        return tuple(float(value) for value in profile.fixed_command)
    bounds = profile.command_bounds
    assert bounds is not None
    rng = np.random.default_rng(seed)
    vx = float(rng.uniform(bounds.vx[0], bounds.vx[1]))
    if profile.name == "sampled_forward":
        return vx, 0.0, 0.0
    vy = float(rng.uniform(bounds.vy[0], bounds.vy[1]))
    wz = float(rng.uniform(bounds.wz[0], bounds.wz[1]))
    return vx, vy, wz


class TrialScenario(BaseModel):
    """One frozen trial scenario for paired policy evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str
    master_seed: int
    trial_index: int
    scenario_profile: str
    protocol_id: str
    protocol_version: str
    axis_name: str
    requested_severity: float
    effective_severity: float
    episode_seed: int
    command_seed: int
    initial_state_seed: int
    disturbance_seed: int
    cmd_vel: tuple[float, float, float]
    initial_state_strategy: str = "nominal"
    initial_qpos_override: tuple[float, ...] | None = None
    initial_qvel_override: tuple[float, ...] | None = None
    disturbance_stochastic: bool
    deterministic_repeat: bool
    scenario_sha256: str


class SeedLedger(BaseModel):
    """Ordered, reproducible set of trial scenarios.

    ``ledger_sha256`` is a severity-independent digest of the randomization
    schedule (commands and seeds). ``with_severity`` preserves that digest and
    all random realizations while changing the requested/effective severity.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = SEED_LEDGER_VERSION
    protocol_id: str
    protocol_version: str
    master_seed: int
    scenario_profile: str
    axis_name: str
    requested_severity: float
    effective_severity: float
    n_trials: int
    trials: tuple[TrialScenario, ...]
    ledger_sha256: str

    @model_validator(mode="after")
    def _validate_ledger(self) -> Self:
        if self.axis_name not in CANONICAL_AXES:
            raise ValueError(f"unknown axis {self.axis_name!r}")
        if self.n_trials <= 0:
            raise ValueError("n_trials must be positive")
        if len(self.trials) != self.n_trials:
            raise ValueError(
                f"ledger has {len(self.trials)} trials but n_trials={self.n_trials}"
            )
        expected = _ledger_digest(
            protocol_id=self.protocol_id,
            protocol_version=self.protocol_version,
            master_seed=self.master_seed,
            scenario_profile=self.scenario_profile,
            axis_name=self.axis_name,
            n_trials=self.n_trials,
            trials=self.trials,
        )
        if self.ledger_sha256 != expected:
            raise ValueError("seed ledger SHA-256 does not match its contents")
        return self

    def __iter__(self) -> Iterator[TrialScenario]:
        return iter(self.trials)

    def __len__(self) -> int:
        return len(self.trials)

    @property
    def randomization_sha256(self) -> str:
        return self.ledger_sha256

    def prefix(self, n_trials: int) -> SeedLedger:
        """Return the first ``n_trials`` scenarios, preserving seed prefix."""
        count = int(n_trials)
        if count <= 0:
            raise ValueError("n_trials must be positive")
        if count > self.n_trials:
            raise ValueError(
                f"requested prefix {count} exceeds ledger size {self.n_trials}"
            )
        trials = self.trials[:count]
        digest = _ledger_digest(
            protocol_id=self.protocol_id,
            protocol_version=self.protocol_version,
            master_seed=self.master_seed,
            scenario_profile=self.scenario_profile,
            axis_name=self.axis_name,
            n_trials=count,
            trials=trials,
        )
        return SeedLedger(
            schema_version=self.schema_version,
            protocol_id=self.protocol_id,
            protocol_version=self.protocol_version,
            master_seed=self.master_seed,
            scenario_profile=self.scenario_profile,
            axis_name=self.axis_name,
            requested_severity=self.requested_severity,
            effective_severity=self.effective_severity,
            n_trials=count,
            trials=trials,
            ledger_sha256=digest,
        )

    def with_severity(
        self, severity: float, axis_spec: DisturbanceAxisSpec
    ) -> SeedLedger:
        """Return the same randomization schedule at a new severity."""
        if axis_spec.name != self.axis_name:
            raise ValueError(
                f"axis spec {axis_spec.name!r} does not match ledger "
                f"{self.axis_name!r}"
            )
        requested = axis_spec.validate_severity(severity)
        effective = axis_spec.quantize_severity(requested)
        trials = tuple(
            _rebuild_trial(
                trial,
                axis_spec=axis_spec,
                requested_severity=requested,
                effective_severity=effective,
            )
            for trial in self.trials
        )
        return SeedLedger(
            schema_version=self.schema_version,
            protocol_id=self.protocol_id,
            protocol_version=self.protocol_version,
            master_seed=self.master_seed,
            scenario_profile=self.scenario_profile,
            axis_name=self.axis_name,
            requested_severity=requested,
            effective_severity=effective,
            n_trials=self.n_trials,
            trials=trials,
            ledger_sha256=self.ledger_sha256,
        )

    @classmethod
    def from_protocol(
        cls,
        protocol: EvaluationProtocol,
        axis_spec: DisturbanceAxisSpec,
        *,
        severity: float | None = None,
        n_trials: int | None = None,
    ) -> SeedLedger:
        if axis_spec.name != protocol.axis_name:
            raise ValueError(
                f"axis spec {axis_spec.name!r} does not match protocol "
                f"{protocol.axis_name!r}"
            )
        requested = axis_spec.validate_severity(
            protocol.severity if severity is None else severity
        )
        effective = axis_spec.quantize_severity(requested)
        count = int(protocol.n_trials if n_trials is None else n_trials)
        if count <= 0:
            raise ValueError("n_trials must be positive")
        trials = tuple(
            _build_trial(
                protocol=protocol,
                axis_spec=axis_spec,
                trial_index=index,
                requested_severity=requested,
                effective_severity=effective,
            )
            for index in range(count)
        )
        digest = _ledger_digest(
            protocol_id=protocol.protocol_id,
            protocol_version=protocol.protocol_version,
            master_seed=protocol.master_seed,
            scenario_profile=protocol.scenario_profile.name,
            axis_name=protocol.axis_name,
            n_trials=count,
            trials=trials,
        )
        return SeedLedger(
            protocol_id=protocol.protocol_id,
            protocol_version=protocol.protocol_version,
            master_seed=protocol.master_seed,
            scenario_profile=protocol.scenario_profile.name,
            axis_name=protocol.axis_name,
            requested_severity=requested,
            effective_severity=effective,
            n_trials=count,
            trials=trials,
            ledger_sha256=digest,
        )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def export_json(self, path: str | Path) -> Path:
        output = Path(path).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                self.to_dict(),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return output

    def export_csv(self, path: str | Path) -> Path:
        output = Path(path).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        columns = [
            "scenario_id",
            "trial_index",
            "episode_seed",
            "command_seed",
            "initial_state_seed",
            "disturbance_seed",
            "cmd_vx",
            "cmd_vy",
            "cmd_wz",
            "axis_name",
            "requested_severity",
            "effective_severity",
            "scenario_profile",
            "disturbance_stochastic",
            "deterministic_repeat",
            "scenario_sha256",
        ]
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for trial in self.trials:
                writer.writerow(
                    {
                        "scenario_id": trial.scenario_id,
                        "trial_index": trial.trial_index,
                        "episode_seed": trial.episode_seed,
                        "command_seed": trial.command_seed,
                        "initial_state_seed": trial.initial_state_seed,
                        "disturbance_seed": trial.disturbance_seed,
                        "cmd_vx": trial.cmd_vel[0],
                        "cmd_vy": trial.cmd_vel[1],
                        "cmd_wz": trial.cmd_vel[2],
                        "axis_name": trial.axis_name,
                        "requested_severity": trial.requested_severity,
                        "effective_severity": trial.effective_severity,
                        "scenario_profile": trial.scenario_profile,
                        "disturbance_stochastic": trial.disturbance_stochastic,
                        "deterministic_repeat": trial.deterministic_repeat,
                        "scenario_sha256": trial.scenario_sha256,
                    }
                )
        return output

    @classmethod
    def load_json(cls, path: str | Path) -> SeedLedger:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(payload)


def _scenario_digest(
    *,
    protocol_version: str,
    scenario_profile: str,
    axis_name: str,
    effective_severity: float,
    cmd_vel: Sequence[float],
    initial_state_strategy: str,
    initial_qpos_override: Sequence[float] | None,
    initial_qvel_override: Sequence[float] | None,
    disturbance_seed: int | None,
) -> str:
    return canonical_sha256(
        {
            "protocol_version": protocol_version,
            "scenario_profile": scenario_profile,
            "axis_name": axis_name,
            "effective_severity": float(effective_severity),
            "cmd_vel": [float(value) for value in cmd_vel],
            "initial_state_strategy": initial_state_strategy,
            "initial_qpos_override": (
                None
                if initial_qpos_override is None
                else [float(value) for value in initial_qpos_override]
            ),
            "initial_qvel_override": (
                None
                if initial_qvel_override is None
                else [float(value) for value in initial_qvel_override]
            ),
            "disturbance_seed": disturbance_seed,
        }
    )


def _build_trial(
    *,
    protocol: EvaluationProtocol,
    axis_spec: DisturbanceAxisSpec,
    trial_index: int,
    requested_severity: float,
    effective_severity: float,
) -> TrialScenario:
    profile = protocol.scenario_profile
    command_seed = derive_seed(
        "command",
        master_seed=protocol.master_seed,
        protocol_id=protocol.protocol_id,
        protocol_version=protocol.protocol_version,
        scenario_profile=profile.name,
        trial_index=trial_index,
    )
    initial_state_seed = derive_seed(
        "initial_state",
        master_seed=protocol.master_seed,
        protocol_id=protocol.protocol_id,
        protocol_version=protocol.protocol_version,
        scenario_profile=profile.name,
        trial_index=trial_index,
    )
    episode_seed = derive_seed(
        "episode",
        master_seed=protocol.master_seed,
        protocol_id=protocol.protocol_id,
        protocol_version=protocol.protocol_version,
        scenario_profile=profile.name,
        trial_index=trial_index,
    )
    disturbance_seed = derive_seed(
        "disturbance",
        master_seed=protocol.master_seed,
        protocol_id=protocol.protocol_id,
        protocol_version=protocol.protocol_version,
        scenario_profile=profile.name,
        trial_index=trial_index,
        axis_name=protocol.axis_name,
    )
    command = _sample_command(profile, command_seed)
    stochastic = protocol.axis_name in STOCHASTIC_AXES
    deterministic_repeat = (
        profile.name == "fixed_forward" and not stochastic
    )
    scenario_id = (
        f"{protocol.protocol_id}:{profile.name}:{protocol.axis_name}:"
        f"t{trial_index:06d}:s{effective_severity:g}"
    )
    scenario_hash = _scenario_digest(
        protocol_version=protocol.protocol_version,
        scenario_profile=profile.name,
        axis_name=protocol.axis_name,
        effective_severity=effective_severity,
        cmd_vel=command,
        initial_state_strategy=profile.initial_state_strategy,
        initial_qpos_override=None,
        initial_qvel_override=None,
        disturbance_seed=disturbance_seed if stochastic else None,
    )
    return TrialScenario(
        scenario_id=scenario_id,
        master_seed=protocol.master_seed,
        trial_index=trial_index,
        scenario_profile=profile.name,
        protocol_id=protocol.protocol_id,
        protocol_version=protocol.protocol_version,
        axis_name=protocol.axis_name,
        requested_severity=float(requested_severity),
        effective_severity=float(effective_severity),
        episode_seed=episode_seed,
        command_seed=command_seed,
        initial_state_seed=initial_state_seed,
        disturbance_seed=disturbance_seed,
        cmd_vel=command,
        initial_state_strategy=profile.initial_state_strategy,
        initial_qpos_override=None,
        initial_qvel_override=None,
        disturbance_stochastic=stochastic,
        deterministic_repeat=deterministic_repeat,
        scenario_sha256=scenario_hash,
    )


def _rebuild_trial(
    trial: TrialScenario,
    *,
    axis_spec: DisturbanceAxisSpec,
    requested_severity: float,
    effective_severity: float,
) -> TrialScenario:
    scenario_hash = _scenario_digest(
        protocol_version=trial.protocol_version,
        scenario_profile=trial.scenario_profile,
        axis_name=trial.axis_name,
        effective_severity=effective_severity,
        cmd_vel=trial.cmd_vel,
        initial_state_strategy=trial.initial_state_strategy,
        initial_qpos_override=trial.initial_qpos_override,
        initial_qvel_override=trial.initial_qvel_override,
        disturbance_seed=(
            trial.disturbance_seed if trial.disturbance_stochastic else None
        ),
    )
    return trial.model_copy(
        update={
            "requested_severity": float(requested_severity),
            "effective_severity": float(effective_severity),
            "scenario_sha256": scenario_hash,
            "scenario_id": (
                f"{trial.protocol_id}:{trial.scenario_profile}:"
                f"{trial.axis_name}:t{trial.trial_index:06d}:"
                f"s{effective_severity:g}"
            ),
        }
    )


def _randomization_payload(
    *,
    protocol_id: str,
    protocol_version: str,
    master_seed: int,
    scenario_profile: str,
    axis_name: str,
    n_trials: int,
    trials: Sequence[TrialScenario],
) -> dict[str, Any]:
    # Deliberately excludes requested/effective severity so one frozen ledger
    # can be reused across all severity points of a radius search.
    return {
        "schema_version": SEED_LEDGER_VERSION,
        "protocol_id": protocol_id,
        "protocol_version": protocol_version,
        "master_seed": int(master_seed),
        "scenario_profile": scenario_profile,
        "axis_name": axis_name,
        "n_trials": int(n_trials),
        "trials": [
            {
                "trial_index": trial.trial_index,
                "episode_seed": trial.episode_seed,
                "command_seed": trial.command_seed,
                "initial_state_seed": trial.initial_state_seed,
                "disturbance_seed": trial.disturbance_seed,
                "cmd_vel": list(trial.cmd_vel),
                "initial_state_strategy": trial.initial_state_strategy,
                "initial_qpos_override": trial.initial_qpos_override,
                "initial_qvel_override": trial.initial_qvel_override,
            }
            for trial in trials
        ],
    }


def _ledger_digest(
    *,
    protocol_id: str,
    protocol_version: str,
    master_seed: int,
    scenario_profile: str,
    axis_name: str,
    n_trials: int,
    trials: Sequence[TrialScenario],
) -> str:
    return canonical_sha256(
        _randomization_payload(
            protocol_id=protocol_id,
            protocol_version=protocol_version,
            master_seed=master_seed,
            scenario_profile=scenario_profile,
            axis_name=axis_name,
            n_trials=n_trials,
            trials=trials,
        )
    )
