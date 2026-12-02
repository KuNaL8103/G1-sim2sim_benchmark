"""Statistical metrics for batches of deterministic lockstep episodes.

The primary endpoint for the current calibrated policy family is physical
survival (`completed` vs. `fall`). Tracking RMSE values are reported separately
and are never combined into an unnormalized scalar. Numerical, inference, and
simulation errors are invalid trials, not failures of the policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Sequence

import numpy as np
from scipy.stats import norm

from ..disturbances.episode import EpisodeResult
from .config import TrackingThresholds, canonical_sha256

STATS_ENGINE_VERSION = "1.1"
STOCHASTIC_AXES = ("push_impulse_mps", "obs_noise_scale")


def wilson_score_interval(
    k_falls: int, n_trials: int, confidence: float = 0.95
) -> tuple[float, float, float]:
    """Two-sided Wilson score interval for a binomial fall proportion.

    Returns ``(p_hat, ci_low, ci_high)``. The interval is intentionally not a
    normal/Wald approximation.
    """
    if isinstance(k_falls, bool) or not isinstance(k_falls, (int, np.integer)):
        raise ValueError("k_falls must be an integer")
    if isinstance(n_trials, bool) or not isinstance(n_trials, (int, np.integer)):
        raise ValueError("n_trials must be an integer")
    falls = int(k_falls)
    trials = int(n_trials)
    if trials <= 0:
        raise ValueError("n_trials must be positive")
    if falls < 0 or falls > trials:
        raise ValueError("k_falls must satisfy 0 <= k_falls <= n_trials")
    try:
        conf = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence must be numeric") from exc
    if not math.isfinite(conf) or not 0.0 < conf < 1.0:
        raise ValueError("confidence must be finite and strictly between 0 and 1")

    p_hat = falls / trials
    z = float(norm.ppf(1.0 - (1.0 - conf) / 2.0))
    z2 = z * z
    denominator = 1.0 + z2 / trials
    center = (p_hat + z2 / (2.0 * trials)) / denominator
    half_width = (
        z
        * math.sqrt(
            p_hat * (1.0 - p_hat) / trials + z2 / (4.0 * trials * trials)
        )
        / denominator
    )
    ci_low = max(0.0, center - half_width)
    ci_high = min(1.0, center + half_width)
    if falls == 0:
        ci_low = 0.0
    if falls == trials:
        ci_high = 1.0
    if not all(
        math.isfinite(value) for value in (p_hat, ci_low, ci_high)
    ):
        raise RuntimeError("Wilson interval produced a non-finite value")
    if not (0.0 <= ci_low <= p_hat <= ci_high <= 1.0):
        # Roundoff at the boundaries can make the ordering appear violated by
        # an ulp; clamp rather than returning an invalid interval.
        ci_low = min(max(0.0, ci_low), p_hat)
        ci_high = max(min(1.0, ci_high), p_hat)
    return float(p_hat), float(ci_low), float(ci_high)


def required_zero_fall_trials(
    confidence: float = 0.95, max_fall_rate: float = 0.10
) -> int:
    """Minimum n for a zero-fall Wilson upper bound at or below threshold."""
    conf = float(confidence)
    threshold = float(max_fall_rate)
    if not math.isfinite(conf) or not 0.0 < conf < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("max_fall_rate must be strictly between 0 and 1")
    z = float(norm.ppf(1.0 - (1.0 - conf) / 2.0))
    return int(math.ceil(z * z * (1.0 - threshold) / threshold))


def _mean_std(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    array = np.asarray(values, dtype=np.float64)
    return float(np.mean(array)), float(np.std(array, ddof=0))


def _quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


@dataclass(slots=True)
class BatchMetrics:
    """Aggregated metrics for one policy/axis/severity/protocol batch."""

    n_requested: int
    n_attempted: int
    n_valid: int
    n_completed: int
    n_falls: int
    n_numerical_failures: int
    n_inference_errors: int
    n_simulation_errors: int
    n_invalid: int
    n_missing: int
    fall_rate: float | None
    survival_rate: float | None
    wilson_ci_low: float | None
    wilson_ci_high: float | None
    confidence: float
    wilson_applicable: bool
    mean_survival_time: float | None
    std_survival_time: float | None
    median_survival_time: float | None
    min_survival_time: float | None
    vx_rmse_mean: float | None
    vx_rmse_std: float | None
    vy_rmse_mean: float | None
    vy_rmse_std: float | None
    wz_rmse_mean: float | None
    wz_rmse_std: float | None
    valid_vx_rmse_mean: float | None
    valid_vx_rmse_std: float | None
    valid_vy_rmse_mean: float | None
    valid_vy_rmse_std: float | None
    valid_wz_rmse_mean: float | None
    valid_wz_rmse_std: float | None
    completed_vx_rmse_mean: float | None
    completed_vx_rmse_std: float | None
    completed_vy_rmse_mean: float | None
    completed_vy_rmse_std: float | None
    completed_wz_rmse_mean: float | None
    completed_wz_rmse_std: float | None
    mean_torque_norm: float | None
    requested_severity: float | None
    effective_severity: float | None
    effective_parameters: dict[str, Any]
    effective_parameters_mixed: bool
    policy_id: str | None
    variant_name: str | None
    policy_seed: int | None
    policy_sha256: str | None
    policy_provenance: dict[str, Any] | None
    scenario_protocol_id: str | None
    scenario_profile: str | None
    n_unique_effective_scenarios: int
    n_unique_seed_identifiers: int
    n_unique_trajectory_hashes: int
    deterministic_repeat: bool
    statistical_interpretation: str
    batch_complete: bool
    batch_valid: bool
    acceptance_eligible: bool
    tracking_status: str
    tracking_qualified: bool | None
    notes: list[str]
    stats_engine_version: str = STATS_ENGINE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            item.name: getattr(self, item.name)
            for item in fields(self)
        }


def _episode_is_deterministic_repeat(episode: EpisodeResult) -> bool:
    if episode.axis_name in STOCHASTIC_AXES:
        return False
    return not episode.push_events


def _physical_effective_parameters(
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Strip realization metadata that does not change the physical config."""
    ignored = {
        "seed",
        "steps_applied",
        "activation_time_sec",
        "first_push_time_sec",
        "first_push_delay_sec",
    }
    return {
        str(key): value
        for key, value in parameters.items()
        if key not in ignored
    }


def compute_batch_metrics(
    episodes: Sequence[EpisodeResult],
    confidence: float = 0.95,
    *,
    scenario_hashes: Sequence[str] | None = None,
    deterministic_repeat_flags: Sequence[bool] | None = None,
    tracking_thresholds: TrackingThresholds | None = None,
    expected_n_trials: int | None = None,
    protocol_id: str | None = None,
    scenario_profile: str | None = None,
) -> BatchMetrics:
    """Aggregate episode results without hiding unfavorable outcomes.

    ``fall_rate`` and ``survival_rate`` are conditional on valid physical
    episodes (completed + falls). Infrastructure failures are reported
    separately and make the batch ineligible for an ordinary acceptance
    decision.
    """
    episodes = list(episodes)
    n_attempted = len(episodes)
    n_requested = (
        int(expected_n_trials)
        if expected_n_trials is not None
        else n_attempted
    )
    if n_requested < n_attempted:
        n_requested = n_attempted
    n_missing = max(0, n_requested - n_attempted)

    completed: list[EpisodeResult] = []
    falls: list[EpisodeResult] = []
    numerical: list[EpisodeResult] = []
    inference: list[EpisodeResult] = []
    simulation: list[EpisodeResult] = []
    unknown: list[EpisodeResult] = []
    for episode in episodes:
        reason = episode.termination_reason
        if reason == "completed":
            completed.append(episode)
        elif reason == "fall":
            falls.append(episode)
        elif reason == "numerical_failure" or episode.numerical_failure:
            numerical.append(episode)
        elif reason == "inference_error":
            inference.append(episode)
        elif reason == "simulation_error":
            simulation.append(episode)
        else:
            unknown.append(episode)

    valid = completed + falls
    n_valid = len(valid)
    n_invalid = (
        len(numerical)
        + len(inference)
        + len(simulation)
        + len(unknown)
        + n_missing
    )
    n_falls = len(falls)
    n_completed = len(completed)
    batch_complete = n_attempted >= n_requested and n_missing == 0

    notes: list[str] = []
    if n_invalid:
        notes.append(
            "Infrastructure failures/missing trials are excluded from valid-"
            "episode rates; the batch is not eligible for an ordinary "
            "robustness acceptance decision."
        )
    if n_missing:
        notes.append(f"{n_missing} requested trials were not attempted.")
    if unknown:
        notes.append(
            f"{len(unknown)} episodes have an unrecognized termination reason."
        )

    fall_rate = (n_falls / n_valid) if n_valid else None
    survival_rate = (n_completed / n_valid) if n_valid else None

    unique_scenarios = (
        len(set(scenario_hashes))
        if scenario_hashes is not None
        else len(
            {
                canonical_sha256(
                    {
                        "axis": episode.axis_name,
                        "severity": episode.effective_severity,
                        "cmd": list(episode.cmd_vel),
                        "effective_parameters": _physical_effective_parameters(
                            episode.effective_parameters
                        ),
                        "push_events": episode.push_events,
                    }
                )
                for episode in valid
            }
        )
    )
    unique_seeds = len({episode.episode_seed for episode in episodes})
    unique_hashes = len(
        {
            episode.trajectory_sha256
            for episode in episodes
            if episode.trajectory_sha256 is not None
        }
    )

    if deterministic_repeat_flags is not None:
        repeat_flags = list(deterministic_repeat_flags)
        deterministic_repeat = (
            n_valid > 1
            and len(repeat_flags) >= n_attempted
            and all(repeat_flags[:n_attempted])
        )
    else:
        deterministic_repeat = (
            n_valid > 1
            and unique_scenarios == 1
            and all(_episode_is_deterministic_repeat(episode) for episode in valid)
        )

    if not batch_complete:
        interpretation = "invalid_batch"
    elif n_valid == 0:
        interpretation = "invalid_batch"
    elif n_invalid:
        interpretation = "invalid_batch"
    elif deterministic_repeat:
        interpretation = "deterministic_repeat_only"
    else:
        interpretation = "sampled"

    wilson_applicable = (
        interpretation == "sampled" and batch_complete and n_valid > 0
    )
    ci_low: float | None = None
    ci_high: float | None = None
    if n_valid > 0 and interpretation != "deterministic_repeat_only":
        _, ci_low, ci_high = wilson_score_interval(
            n_falls, n_valid, confidence
        )
    if interpretation == "deterministic_repeat_only":
        notes.append(
            "All valid episodes are deterministic repeats of the same effective "
            "scenario. Wilson intervals and confidence-bound acceptance are "
            "not statistically applicable."
        )
    if interpretation == "invalid_batch":
        notes.append(
            "This batch is incomplete or contains infrastructure failures; it "
            "cannot be used as an ordinary successful robustness observation."
        )
    if n_valid > 1 and n_completed > 0 and n_falls > 0:
        notes.append(
            "All-valid RMSE includes pre-fall trajectory segments; completed-"
            "only RMSE can be biased toward more stable episodes."
        )

    survival_values = [float(episode.survival_time_sec) for episode in valid]
    mean_survival, std_survival = _mean_std(survival_values)
    median_survival = _quantile(survival_values, 0.5)
    min_survival = min(survival_values) if survival_values else None

    def _metric_values(
        subset: Sequence[EpisodeResult], name: str
    ) -> list[float]:
        return [
            float(value)
            for value in (getattr(episode, name) for episode in subset)
            if value is not None
        ]

    valid_vx = _metric_values(valid, "vx_rmse")
    valid_vy = _metric_values(valid, "vy_rmse")
    valid_wz = _metric_values(valid, "wz_rmse")
    completed_vx = _metric_values(completed, "vx_rmse")
    completed_vy = _metric_values(completed, "vy_rmse")
    completed_wz = _metric_values(completed, "wz_rmse")
    valid_vx_mean, valid_vx_std = _mean_std(valid_vx)
    valid_vy_mean, valid_vy_std = _mean_std(valid_vy)
    valid_wz_mean, valid_wz_std = _mean_std(valid_wz)
    completed_vx_mean, completed_vx_std = _mean_std(completed_vx)
    completed_vy_mean, completed_vy_std = _mean_std(completed_vy)
    completed_wz_mean, completed_wz_std = _mean_std(completed_wz)

    torque_values = [
        float(episode.mean_torque_norm)
        for episode in valid
        if episode.mean_torque_norm is not None
    ]
    mean_torque_norm = (
        float(np.mean(torque_values)) if torque_values else None
    )

    tracking_status = "tracking_not_evaluated"
    tracking_qualified: bool | None = None
    if tracking_thresholds is not None:
        if not completed:
            tracking_status = "tracking_not_qualified"
            tracking_qualified = False
            notes.append(
                "Tracking qualification requires at least one completed episode."
            )
        else:
            checks = (
                completed_vx_mean is not None
                and completed_vx_mean <= tracking_thresholds.max_vx_rmse,
                completed_vy_mean is not None
                and completed_vy_mean <= tracking_thresholds.max_vy_rmse,
                completed_wz_mean is not None
                and completed_wz_mean <= tracking_thresholds.max_wz_rmse,
            )
            tracking_qualified = all(checks)
            tracking_status = (
                "tracking_qualified"
                if tracking_qualified
                else "tracking_not_qualified"
            )
            if not tracking_qualified:
                notes.append(
                    "Nominal/disturbance tracking thresholds were not met; "
                    "survival alone does not qualify as accurate locomotion."
                )

    first_valid = valid[0] if valid else (episodes[0] if episodes else None)
    policy_ids = {(episode.policy_id, episode.policy_sha256) for episode in episodes}
    mixed_policy = len(policy_ids) > 1
    axes = {episode.axis_name for episode in episodes}
    mixed_axis = len(axes) > 1
    if mixed_policy:
        notes.append("Batch mixes multiple policy identities/hashes.")
    if mixed_axis:
        notes.append("Batch mixes multiple disturbance axes.")

    effective_config_hashes = {
        canonical_sha256(
            _physical_effective_parameters(episode.effective_parameters)
        )
        for episode in valid
    }
    effective_parameters_mixed = len(effective_config_hashes) > 1
    if effective_parameters_mixed:
        notes.append(
            "Effective disturbance parameters differ within the batch."
        )
        interpretation = "invalid_batch"
        wilson_applicable = False

    batch_valid = (
        batch_complete
        and n_invalid == 0
        and not mixed_policy
        and not mixed_axis
        and not effective_parameters_mixed
        and n_valid > 0
    )
    acceptance_eligible = batch_valid and interpretation != "invalid_batch"

    return BatchMetrics(
        n_requested=n_requested,
        n_attempted=n_attempted,
        n_valid=n_valid,
        n_completed=n_completed,
        n_falls=n_falls,
        n_numerical_failures=len(numerical),
        n_inference_errors=len(inference),
        n_simulation_errors=len(simulation),
        n_invalid=n_invalid,
        n_missing=n_missing,
        fall_rate=fall_rate,
        survival_rate=survival_rate,
        wilson_ci_low=ci_low,
        wilson_ci_high=ci_high,
        confidence=float(confidence),
        wilson_applicable=bool(wilson_applicable),
        mean_survival_time=mean_survival,
        std_survival_time=std_survival,
        median_survival_time=median_survival,
        min_survival_time=min_survival,
        vx_rmse_mean=valid_vx_mean,
        vx_rmse_std=valid_vx_std,
        vy_rmse_mean=valid_vy_mean,
        vy_rmse_std=valid_vy_std,
        wz_rmse_mean=valid_wz_mean,
        wz_rmse_std=valid_wz_std,
        valid_vx_rmse_mean=valid_vx_mean,
        valid_vx_rmse_std=valid_vx_std,
        valid_vy_rmse_mean=valid_vy_mean,
        valid_vy_rmse_std=valid_vy_std,
        valid_wz_rmse_mean=valid_wz_mean,
        valid_wz_rmse_std=valid_wz_std,
        completed_vx_rmse_mean=completed_vx_mean,
        completed_vx_rmse_std=completed_vx_std,
        completed_vy_rmse_mean=completed_vy_mean,
        completed_vy_rmse_std=completed_vy_std,
        completed_wz_rmse_mean=completed_wz_mean,
        completed_wz_rmse_std=completed_wz_std,
        mean_torque_norm=mean_torque_norm,
        requested_severity=(
            float(first_valid.severity) if first_valid is not None else None
        ),
        effective_severity=(
            float(first_valid.effective_severity)
            if first_valid is not None
            else None
        ),
        effective_parameters=(
            dict(first_valid.effective_parameters)
            if first_valid is not None
            else {}
        ),
        effective_parameters_mixed=effective_parameters_mixed,
        policy_id=first_valid.policy_id if first_valid is not None else None,
        variant_name=(
            first_valid.variant_name if first_valid is not None else None
        ),
        policy_seed=(
            first_valid.policy_seed if first_valid is not None else None
        ),
        policy_sha256=(
            first_valid.policy_sha256 if first_valid is not None else None
        ),
        policy_provenance=(
            dict(first_valid.policy_provenance)
            if first_valid is not None
            else None
        ),
        scenario_protocol_id=protocol_id,
        scenario_profile=scenario_profile,
        n_unique_effective_scenarios=unique_scenarios,
        n_unique_seed_identifiers=unique_seeds,
        n_unique_trajectory_hashes=unique_hashes,
        deterministic_repeat=bool(deterministic_repeat),
        statistical_interpretation=interpretation,
        batch_complete=bool(batch_complete),
        batch_valid=bool(batch_valid),
        acceptance_eligible=bool(acceptance_eligible),
        tracking_status=tracking_status,
        tracking_qualified=tracking_qualified,
        notes=notes,
    )
