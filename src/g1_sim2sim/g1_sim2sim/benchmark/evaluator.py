"""Deterministic batch evaluation using the Task 7 lockstep episode engine."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Sequence

from ..disturbances.config import DisturbanceAxisSpec, DisturbanceConfig, load_disturbance_config
from ..disturbances.episode import EpisodeResult, run_disturbed_episode
from ..disturbances.injector import DisturbanceInjector
from .cache import (
    CacheIdentityContext,
    ResultCache,
    batch_cache_config,
    canonical_sha256,
    episode_cache_config,
)
from .config import EvaluationProtocol, TrackingThresholds
from .seed_ledger import SeedLedger, TrialScenario
from .stats_engine import BatchMetrics, compute_batch_metrics

LOGGER = logging.getLogger(__name__)

EpisodeRunner = Callable[[TrialScenario, EvaluationProtocol], EpisodeResult]


@dataclass(slots=True)
class BatchEvaluationResult:
    policy_id: str
    variant_name: str
    policy_seed: int | None
    policy_sha256: str | None
    policy_provenance: dict[str, Any]
    axis_name: str
    axis_unit: str
    requested_severity: float
    effective_severity: float
    effective_parameters: dict[str, Any]
    protocol_id: str
    protocol_version: str
    protocol_sha256: str
    scenario_profile: str
    seed_ledger_sha256: str
    duration_sec: float
    effective_duration_sec: float
    episode_cache_keys: list[str | None]
    episodes: list[EpisodeResult]
    batch_metrics: BatchMetrics
    batch_result_key: str | None
    cache_hits: int
    cache_misses: int
    simulator_episodes_executed: int
    wall_time_sec: float
    batch_complete: bool
    batch_valid: bool
    notes: list[str]
    cache_hit: bool = False

    def episode_summaries(self) -> list[dict[str, Any]]:
        return [episode.to_dict() for episode in self.episodes]

    def to_dict(self) -> dict[str, Any]:
        payload = {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if item.name != "episodes"
        }
        payload["episodes"] = self.episode_summaries()
        payload["batch_metrics"] = self.batch_metrics.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BatchEvaluationResult:
        data = dict(payload)
        episodes = [EpisodeResult(**item) for item in data.pop("episodes")]
        metrics_payload = data.pop("batch_metrics")
        metrics = BatchMetrics(**metrics_payload)
        return cls(episodes=episodes, batch_metrics=metrics, **data)


def _policy_metadata(
    runner: Any | None, episodes: Sequence[EpisodeResult]
) -> tuple[
    str, str, int | None, str | None, dict[str, Any]
]:
    if episodes:
        first = episodes[0]
        return (
            first.policy_id,
            first.variant_name,
            first.policy_seed,
            first.policy_sha256,
            dict(first.policy_provenance),
        )
    if (
        runner is not None
        and getattr(runner, "external_contract", None) is not None
        and hasattr(runner, "provenance_record")
    ):
        record = dict(runner.provenance_record())
        return (
            str(record.get("policy_id", "external_reference")),
            "external_reference",
            (
                int(record["training_seed"])
                if record.get("training_seed") is not None
                else None
            ),
            record.get("policy_sha256"),
            record,
        )
    sidecar = getattr(runner, "sidecar", None) if runner is not None else None
    if sidecar is None:
        return (
            "unknown",
            "unknown",
            None,
            None,
            {
                "engine_origin": "unknown",
                "source": "unknown",
                "is_calibrated": None,
                "is_reinforcement_learning_policy": None,
                "description": "policy metadata unavailable",
            },
        )
    policy_id = str(
        getattr(sidecar, "policy_id", "")
        or getattr(sidecar, "policy_name", "unknown")
    )
    source = str(getattr(sidecar, "source", "unknown"))
    is_calibrated = source == "fast_calibrated"
    return (
        policy_id,
        str(getattr(sidecar, "variant_name", "unknown")),
        (
            int(sidecar.seed)
            if getattr(sidecar, "seed", None) is not None
            else None
        ),
        getattr(sidecar, "onnx_sha256", None) or None,
        {
            "engine_origin": str(getattr(sidecar, "engine_origin", "unknown")),
            "source": source,
            "is_calibrated": is_calibrated,
            "is_reinforcement_learning_policy": False if is_calibrated else None,
            "description": (
                "deterministically calibrated controller, not an independently "
                "RL-trained mjlab/Isaac Lab policy"
                if is_calibrated
                else "external policy artifact; training provenance not verified"
            ),
        },
    )


def _validate_provenance(
    provenance: dict[str, Any], requirement: str
) -> None:
    source = str(provenance.get("source", "unknown"))
    if requirement == "any":
        return
    if requirement == "calibrated_only" and source != "fast_calibrated":
        raise ValueError(
            "protocol requires a calibrated policy, but policy source is "
            f"{source!r}"
        )
    if requirement == "non_calibrated_only" and source == "fast_calibrated":
        raise ValueError(
            "protocol requires a non-calibrated external policy, but policy "
            "source is 'fast_calibrated'"
        )


def _episode_matches(
    episode: EpisodeResult,
    scenario: TrialScenario,
    effective_duration: float,
) -> bool:
    if episode.axis_name != scenario.axis_name:
        return False
    if not math.isclose(
        float(episode.severity),
        float(scenario.requested_severity),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        return False
    if not math.isclose(
        float(episode.effective_severity),
        float(scenario.effective_severity),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        return False
    if tuple(episode.cmd_vel) != tuple(float(v) for v in scenario.cmd_vel):
        return False
    if int(episode.episode_seed) != int(scenario.episode_seed):
        return False
    if (
        episode.disturbance_seed is not None
        and int(episode.disturbance_seed) != int(scenario.disturbance_seed)
    ):
        return False
    if not math.isclose(
        float(episode.duration_sec),
        float(effective_duration),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        return False
    return True


def evaluate_policy_batch(
    sim: Any | None,
    runner: Any | None,
    axis_spec: DisturbanceAxisSpec,
    severity: float,
    protocol: EvaluationProtocol,
    seed_ledger: SeedLedger | None = None,
    cache: ResultCache | None = None,
    *,
    episode_runner: EpisodeRunner | None = None,
    cache_context: CacheIdentityContext | None = None,
    disturbance_config: DisturbanceConfig | None = None,
    capture_trace: bool = False,
) -> BatchEvaluationResult:
    """Evaluate one policy at one physical disturbance severity.

    When ``episode_runner`` is supplied, the evaluator does not require MuJoCo
    or an ONNX model. This is the injection point used by synthetic statistical
    and search tests.
    """
    if axis_spec.name not in (
        protocol.axis_name,
    ):
        raise ValueError(
            f"axis spec {axis_spec.name!r} does not match protocol "
            f"{protocol.axis_name!r}"
        )
    requested = axis_spec.validate_severity(severity)
    effective = axis_spec.quantize_severity(requested)
    point_protocol = protocol.with_overrides(
        axis_name=axis_spec.name, severity=float(requested)
    )

    if disturbance_config is None:
        if sim is not None and getattr(sim, "disturbance_injector", None) is not None:
            disturbance_config = sim.disturbance_injector.config
        else:
            disturbance_config = load_disturbance_config()
    else:
        disturbance_config.axis(axis_spec.name).validate_severity(requested)

    if seed_ledger is None:
        ledger = SeedLedger.from_protocol(
            point_protocol, axis_spec, severity=requested
        )
    else:
        if seed_ledger.axis_name != axis_spec.name:
            raise ValueError(
                f"seed ledger axis {seed_ledger.axis_name!r} does not match "
                f"{axis_spec.name!r}"
            )
        if seed_ledger.protocol_id != protocol.protocol_id:
            raise ValueError("seed ledger protocol_id does not match protocol")
        if seed_ledger.protocol_version != protocol.protocol_version:
            raise ValueError(
                "seed ledger protocol_version does not match protocol"
            )
        if seed_ledger.scenario_profile != protocol.scenario_profile.name:
            raise ValueError(
                "seed ledger scenario_profile does not match protocol"
            )
        if seed_ledger.master_seed != protocol.master_seed:
            raise ValueError("seed ledger master_seed does not match protocol")
        if len(seed_ledger) < protocol.n_trials:
            raise ValueError(
                f"seed ledger has {len(seed_ledger)} trials but protocol "
                f"requests {protocol.n_trials}"
            )
        ledger = seed_ledger.prefix(protocol.n_trials)
        if not math.isclose(
            ledger.requested_severity,
            requested,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            ledger = ledger.with_severity(requested, axis_spec)

    control_dt = 0.02
    if sim is not None:
        control_dt = float(
            sim.contract.physics_dt * int(sim.contract.decimation)
        )
    effective_duration = point_protocol.effective_duration(control_dt)

    if cache is not None and cache_context is None:
        if sim is None or runner is None:
            raise ValueError(
                "cache identity requires sim and runner or an explicit "
                "cache_context"
            )
        cache_context = CacheIdentityContext.from_sim_runner(
            sim, runner, disturbance_config
        )

    created_injector = False
    if episode_runner is None:
        if sim is None or runner is None:
            raise ValueError(
                "sim and runner are required unless an episode_runner is supplied"
            )
        if sim.disturbance_injector is None:
            DisturbanceInjector(sim, disturbance_config)
            created_injector = True

    started = time.perf_counter()
    episodes: list[EpisodeResult] = []
    episode_keys: list[str | None] = []
    cache_hits = 0
    cache_misses = 0
    simulator_episodes = 0

    try:
        for scenario in ledger.trials:
            episode_config: dict[str, Any] | None = None
            key: str | None = None
            if cache_context is not None:
                episode_config = episode_cache_config(
                    cache_context,
                    scenario,
                    point_protocol,
                    axis_spec,
                    effective_duration,
                    control_dt,
                )
                key = canonical_sha256(episode_config)
            episode_keys.append(key)

            cached: EpisodeResult | None = None
            cache_status = "miss"
            if cache is not None and key is not None:
                candidate = cache.get_episode(key)
                if candidate is not None and _episode_matches(
                    candidate, scenario, effective_duration
                ):
                    cached = candidate
                    cache_hits += 1
                    cache_status = "hit"
                else:
                    cache_misses += 1
                    if candidate is not None:
                        LOGGER.warning(
                            "cached episode %s did not match requested scenario; "
                            "recomputing",
                            key,
                        )
            elif cache is not None:
                raise ValueError("cache is enabled without a cache identity context")

            if cached is None:
                if episode_runner is not None:
                    result = episode_runner(scenario, point_protocol)
                else:
                    result = run_disturbed_episode(
                        sim,
                        runner,
                        scenario.axis_name,
                        scenario.requested_severity,
                        scenario.cmd_vel,
                        duration_sec=effective_duration,
                        seed=scenario.episode_seed,
                        config=disturbance_config,
                        initial_qpos_override=(
                            None
                            if scenario.initial_qpos_override is None
                            else list(scenario.initial_qpos_override)
                        ),
                        initial_qvel_override=(
                            None
                            if scenario.initial_qvel_override is None
                            else list(scenario.initial_qvel_override)
                        ),
                        disturbance_seed=scenario.disturbance_seed,
                        capture_trace=capture_trace,
                    )
                    simulator_episodes += 1
                if not _episode_matches(result, scenario, effective_duration):
                    raise ValueError(
                        "episode result metadata does not match the requested "
                        f"scenario {scenario.scenario_id}"
                    )
                if cache_context is not None and result.policy_sha256 is not None:
                    if (
                        cache_context.policy_onnx_sha256
                        and result.policy_sha256
                        != cache_context.policy_onnx_sha256
                    ):
                        raise ValueError(
                            "episode policy SHA-256 does not match cache identity"
                        )
                if cache is not None and key is not None:
                    if result.termination_reason in ("completed", "fall"):
                        path = cache.put_episode(key, episode_config or {}, result)
                        cache_status = "computed"
                        result_path = str(path)
                    else:
                        cache_status = "computed_invalid"
                        result_path = ""
                else:
                    result_path = ""
            else:
                result = cached
                result_path = (
                    str(cache.record_path("episode", key))
                    if cache is not None and key is not None
                    else ""
                )

            episodes.append(result)
            if cache is not None:
                cache.record_audit(
                    {
                        "record_type": "episode",
                        "key": key or "",
                        "policy_id": result.policy_id,
                        "policy_sha256": result.policy_sha256 or "",
                        "axis_name": result.axis_name,
                        "requested_severity": result.severity,
                        "effective_severity": result.effective_severity,
                        "scenario_id": scenario.scenario_id,
                        "seed_ledger_sha256": ledger.ledger_sha256,
                        "protocol_id": point_protocol.protocol_id,
                        "n_trials": 1,
                        "cache_status": cache_status,
                        "validity_status": result.termination_reason,
                        "result_path": result_path,
                    }
                )

        metrics = compute_batch_metrics(
            episodes,
            confidence=point_protocol.confidence,
            scenario_hashes=[
                trial.scenario_sha256 for trial in ledger.trials[: len(episodes)]
            ],
            deterministic_repeat_flags=[
                trial.deterministic_repeat
                for trial in ledger.trials[: len(episodes)]
            ],
            tracking_thresholds=point_protocol.tracking_thresholds,
            expected_n_trials=point_protocol.n_trials,
            protocol_id=point_protocol.protocol_id,
            scenario_profile=point_protocol.scenario_profile.name,
        )
        policy_id, variant_name, policy_seed, policy_sha, provenance = (
            _policy_metadata(runner, episodes)
        )
        _validate_provenance(
            provenance, point_protocol.policy_provenance_requirement
        )
    finally:
        if created_injector and sim is not None:
            injector = sim.disturbance_injector
            if injector is not None:
                sim.detach_disturbance(injector)

    batch_key: str | None = None
    if (
        cache is not None
        and metrics.batch_valid
        and all(key is not None for key in episode_keys)
    ):
        batch_config = batch_cache_config(
            [key for key in episode_keys if key is not None],
            n_requested=point_protocol.n_trials,
            confidence=point_protocol.confidence,
            acceptance_mode=point_protocol.acceptance_mode,
            max_fall_rate=point_protocol.max_fall_rate,
            tracking_thresholds=point_protocol.tracking_thresholds,
            protocol_sha256=point_protocol.digest(),
            seed_ledger_sha256=ledger.ledger_sha256,
        )
        batch_key = canonical_sha256(batch_config)
        batch_summary = {
            "batch_metrics": metrics.to_dict(),
            "episode_cache_keys": episode_keys,
            "batch_complete": metrics.batch_complete,
            "batch_valid": metrics.batch_valid,
        }
        path = cache.put_batch(batch_key, batch_config, batch_summary)
        cache.record_audit(
            {
                "record_type": "batch",
                "key": batch_key,
                "policy_id": policy_id,
                "policy_sha256": policy_sha or "",
                "axis_name": axis_spec.name,
                "requested_severity": requested,
                "effective_severity": effective,
                "scenario_id": ledger.trials[0].scenario_id if ledger.trials else "",
                "seed_ledger_sha256": ledger.ledger_sha256,
                "protocol_id": point_protocol.protocol_id,
                "n_trials": point_protocol.n_trials,
                "cache_status": "computed",
                "validity_status": metrics.statistical_interpretation,
                "result_path": str(path),
            }
        )

    wall_time = time.perf_counter() - started
    return BatchEvaluationResult(
        policy_id=policy_id,
        variant_name=variant_name,
        policy_seed=policy_seed,
        policy_sha256=policy_sha,
        policy_provenance=provenance,
        axis_name=axis_spec.name,
        axis_unit=axis_spec.unit,
        requested_severity=float(requested),
        effective_severity=float(effective),
        effective_parameters=dict(metrics.effective_parameters),
        protocol_id=point_protocol.protocol_id,
        protocol_version=point_protocol.protocol_version,
        protocol_sha256=point_protocol.digest(),
        scenario_profile=point_protocol.scenario_profile.name,
        seed_ledger_sha256=ledger.ledger_sha256,
        duration_sec=float(point_protocol.duration_sec),
        effective_duration_sec=float(effective_duration),
        episode_cache_keys=episode_keys,
        episodes=episodes,
        batch_metrics=metrics,
        batch_result_key=batch_key,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        simulator_episodes_executed=simulator_episodes,
        wall_time_sec=float(wall_time),
        batch_complete=bool(metrics.batch_complete),
        batch_valid=bool(metrics.batch_valid),
        notes=list(metrics.notes),
    )
