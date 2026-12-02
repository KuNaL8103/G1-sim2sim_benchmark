"""Scientifically honest radius aggregation and severity-level table rows.

Radii from different axes have different physical units, so cross-axis work is
performed only on normalized coordinates. Aggregates are descriptive statistics
across calibrated policy seeds, never pooled episode samples or averaged Wilson
intervals.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

from ..disturbances.config import DisturbanceAxisSpec, DisturbanceConfig
from .ablation_config import AblationRunConfig
from .checkpoint import CellRecord, CellKey, planned_cells
from .policy_discovery import PolicyInventory

STATUS_CATEGORIES = {
    "monotonic_converged": "converged",
    "upper_bound_censored": "censored",
    "non_monotonic": "non_monotonic",
    "quantized": "quantized",
    "budget_exhausted": "budget_exhausted",
    "indeterminate": "indeterminate",
    "nominal_indeterminate": "nominal_failed",
    "nominal_failed": "nominal_failed",
    "nominal_tracking_failed": "nominal_tracking_failed",
    "invalid_nominal_batch": "invalid",
    "invalid_evaluation": "invalid",
}
CATEGORY_ORDER = (
    "converged",
    "censored",
    "non_monotonic",
    "quantized",
    "budget_exhausted",
    "indeterminate",
    "nominal_failed",
    "nominal_tracking_failed",
    "invalid",
    "not_evaluated",
    "other",
)
RESOLVED_CATEGORIES = {
    "converged",
    "non_monotonic",
    "quantized",
}


def status_category(status: str | None) -> str:
    if status is None:
        return "not_evaluated"
    return STATUS_CATEGORIES.get(str(status), "other")


def status_is_resolved(category: str) -> bool:
    return category in RESOLVED_CATEGORIES


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _median(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if values else None


def _std(values: Sequence[float]) -> float | None:
    return float(np.std(values, ddof=0)) if values else None


def _normalized(
    radius: float | None, axis_spec: DisturbanceAxisSpec
) -> float | None:
    if radius is None:
        return None
    low = float(axis_spec.severity_min)
    high = float(axis_spec.severity_max)
    span = high - low
    if span <= 0.0:
        raise ValueError("axis severity range must be positive")
    value = (float(radius) - low) / span
    # Physical radii are validated within the axis domain. Clamp only ulp-level
    # floating overshoot; do not silently repair an out-of-domain result.
    if value < -1e-9 or value > 1.0 + 1e-9:
        raise ValueError(
            f"radius {radius} lies outside axis bounds [{low}, {high}]"
        )
    return float(min(1.0, max(0.0, value)))


def summarize_batch_episodes(batch: Any) -> dict[str, Any]:
    """Compact per-batch summary retained beside each probe point."""
    episodes = list(batch.episodes)
    valid = [
        episode
        for episode in episodes
        if episode.termination_reason in ("completed", "fall")
    ]

    def _episode_mean(name: str) -> float | None:
        values = [
            float(value)
            for value in (getattr(episode, name, None) for episode in valid)
            if value is not None
        ]
        return float(np.mean(values)) if values else None

    return {
        "requested_severity": float(batch.requested_severity),
        "effective_severity": float(batch.effective_severity),
        "axis_name": str(batch.axis_name),
        "axis_unit": str(batch.axis_unit),
        "n_requested": int(batch.batch_metrics.n_requested),
        "n_attempted": int(batch.batch_metrics.n_attempted),
        "n_valid": int(batch.batch_metrics.n_valid),
        "n_completed": int(batch.batch_metrics.n_completed),
        "n_falls": int(batch.batch_metrics.n_falls),
        "n_invalid": int(batch.batch_metrics.n_invalid),
        "n_missing": int(batch.batch_metrics.n_missing),
        "n_numerical_failures": int(
            batch.batch_metrics.n_numerical_failures
        ),
        "n_inference_errors": int(batch.batch_metrics.n_inference_errors),
        "n_simulation_errors": int(batch.batch_metrics.n_simulation_errors),
        "mean_commanded_vx": _mean_commanded_vx(valid),
        "mean_vx": _episode_mean("mean_vx"),
        "mean_vy": _episode_mean("mean_vy"),
        "mean_wz": _episode_mean("mean_wz"),
        "mean_torque_norm": batch.batch_metrics.mean_torque_norm,
        "mean_survival_time": batch.batch_metrics.mean_survival_time,
        "fall_rate": batch.batch_metrics.fall_rate,
        "wilson_ci_low": batch.batch_metrics.wilson_ci_low,
        "wilson_ci_high": batch.batch_metrics.wilson_ci_high,
        "wilson_applicable": bool(batch.batch_metrics.wilson_applicable),
        "tracking_status": batch.batch_metrics.tracking_status,
        "vx_rmse_mean": batch.batch_metrics.valid_vx_rmse_mean,
        "vy_rmse_mean": batch.batch_metrics.valid_vy_rmse_mean,
        "wz_rmse_mean": batch.batch_metrics.valid_wz_rmse_mean,
        "completed_vx_rmse_mean": batch.batch_metrics.completed_vx_rmse_mean,
        "completed_vy_rmse_mean": batch.batch_metrics.completed_vy_rmse_mean,
        "completed_wz_rmse_mean": batch.batch_metrics.completed_wz_rmse_mean,
        "effective_parameters": dict(batch.effective_parameters),
        "push_event_count": int(
            sum(len(episode.push_events) for episode in valid)
        ),
        "batch_result_key": batch.batch_result_key,
        "cache_hits": int(batch.cache_hits),
        "cache_misses": int(batch.cache_misses),
        "simulator_episodes_executed": int(
            batch.simulator_episodes_executed
        ),
    }


def _mean_commanded_vx(episodes: Iterable[Any]) -> float | None:
    values = [
        float(episode.cmd_vel[0])
        for episode in episodes
        if len(episode.cmd_vel) == 3
    ]
    return float(np.mean(values)) if values else None


def summarize_nominal_batch(batch: Any) -> dict[str, Any]:
    summary = summarize_batch_episodes(batch)
    summary["mean_commanded_vx"] = _mean_commanded_vx(batch.episodes)
    return summary


def summarize_cached_point(
    point: Any,
    episodes: Sequence[Any],
    *,
    axis_unit: str = "",
) -> dict[str, Any]:
    """Reconstruct a probe-point summary from cached batch episodes."""
    metrics = dict(getattr(point, "metrics", {}) or {})
    valid = [
        episode
        for episode in episodes
        if episode.termination_reason in ("completed", "fall")
    ]

    def _mean(name: str) -> float | None:
        values = [
            float(value)
            for value in (getattr(episode, name, None) for episode in valid)
            if value is not None
        ]
        return float(np.mean(values)) if values else None

    return {
        "requested_severity": float(point.requested_severity),
        "effective_severity": float(point.effective_severity),
        "axis_name": str(metrics.get("axis_name", "")),
        "axis_unit": axis_unit,
        "n_requested": metrics.get("n_requested"),
        "n_attempted": metrics.get("n_attempted"),
        "n_valid": metrics.get("n_valid"),
        "n_completed": metrics.get("n_completed"),
        "n_falls": metrics.get("n_falls"),
        "n_invalid": metrics.get("n_invalid"),
        "n_missing": metrics.get("n_missing"),
        "n_numerical_failures": metrics.get("n_numerical_failures"),
        "n_inference_errors": metrics.get("n_inference_errors"),
        "n_simulation_errors": metrics.get("n_simulation_errors"),
        "mean_commanded_vx": _mean_commanded_vx(valid),
        "mean_vx": _mean("mean_vx"),
        "mean_vy": _mean("mean_vy"),
        "mean_wz": _mean("mean_wz"),
        "mean_torque_norm": metrics.get("mean_torque_norm"),
        "mean_survival_time": metrics.get("mean_survival_time"),
        "fall_rate": metrics.get("fall_rate"),
        "wilson_ci_low": metrics.get("wilson_ci_low"),
        "wilson_ci_high": metrics.get("wilson_ci_high"),
        "wilson_applicable": bool(metrics.get("wilson_applicable", False)),
        "tracking_status": metrics.get("tracking_status"),
        "vx_rmse_mean": metrics.get("valid_vx_rmse_mean"),
        "vy_rmse_mean": metrics.get("valid_vy_rmse_mean"),
        "wz_rmse_mean": metrics.get("valid_wz_rmse_mean"),
        "completed_vx_rmse_mean": metrics.get("completed_vx_rmse_mean"),
        "completed_vy_rmse_mean": metrics.get("completed_vy_rmse_mean"),
        "completed_wz_rmse_mean": metrics.get("completed_wz_rmse_mean"),
        "effective_parameters": dict(metrics.get("effective_parameters") or {}),
        "push_event_count": int(
            sum(len(episode.push_events) for episode in valid)
        ),
        "batch_result_key": getattr(point, "batch_result_key", None),
        "cache_hits": 0,
        "cache_misses": 0,
        "simulator_episodes_executed": 0,
    }


def build_radius_matrix_rows(
    config: AblationRunConfig,
    inventory: PolicyInventory | None,
    records: dict[str, CellRecord],
    disturbance_config: DisturbanceConfig,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in planned_cells(config):
        artifact = None
        if inventory is not None:
            try:
                artifact = inventory.artifact(key.variant, key.policy_seed)
            except KeyError:
                artifact = None
        record = records.get(key.cell_id)
        result = record.result if record is not None else None
        axis_spec = disturbance_config.axis(key.axis)
        status = None if result is None else str(result.get("status"))
        category = status_category(status)
        raw_radius = None if result is None else result.get("robustness_radius")
        if raw_radius is not None:
            raw_radius = float(raw_radius)
        normalized = _normalized(raw_radius, axis_spec)
        metrics = {}
        if result is not None and isinstance(result.get("metrics_at_radius"), dict):
            metrics = dict(result["metrics_at_radius"])
        nominal_metrics = {}
        if result is not None and isinstance(result.get("nominal_metrics"), dict):
            nominal_metrics = dict(result["nominal_metrics"])
        rows.append(
            {
                "run_id": (
                    record.run_id
                    if record is not None
                    else config.profile_id
                ),
                "cell_id": key.cell_id,
                "policy_id": (
                    record.policy_id
                    if record is not None
                    else (artifact.policy_id if artifact is not None else "")
                ),
                "variant": key.variant,
                "policy_seed": int(key.policy_seed),
                "policy_provenance": "fast_calibrated",
                "disturbance_axis": key.axis,
                "axis_unit": axis_spec.unit,
                "severity_min": float(axis_spec.severity_min),
                "severity_max": float(axis_spec.severity_max),
                "cell_state": "evaluated" if result is not None else "not_evaluated",
                "radius_status": status or "not_evaluated",
                "status_category": category,
                "scientifically_resolved": bool(
                    normalized is not None and status_is_resolved(category)
                ),
                "radius_defined": normalized is not None,
                "raw_operational_radius": raw_radius,
                "normalized_operational_radius": normalized,
                "reported_normalized_radius": (
                    None
                    if result is None
                    else result.get("normalized_radius")
                ),
                "last_passing_severity": (
                    None if result is None else result.get("last_passing_severity")
                ),
                "first_failing_severity": (
                    None if result is None else result.get("first_failing_severity")
                ),
                "search_bracket_width": (
                    None
                    if result is None
                    else result.get("normalized_bracket_width")
                ),
                "upper_bound_censored": bool(
                    False if result is None else result.get("upper_bound_censored")
                ),
                "monotonicity_violated": bool(
                    False
                    if result is None
                    else result.get("monotonicity_violated")
                ),
                "nominal_passed": (
                    None if result is None else result.get("nominal_passed")
                ),
                "nominal_tracking_status": (
                    "not_evaluated"
                    if result is None
                    else result.get("nominal_tracking_status")
                ),
                "fall_rate_at_radius": metrics.get("fall_rate"),
                "n_falls_at_radius": metrics.get("n_falls"),
                "n_valid_at_radius": metrics.get("n_valid"),
                "wilson_ci_low_at_radius": metrics.get("wilson_ci_low"),
                "wilson_ci_high_at_radius": metrics.get("wilson_ci_high"),
                "wilson_applicable_at_radius": metrics.get("wilson_applicable"),
                "vx_rmse_at_radius": metrics.get("valid_vx_rmse_mean"),
                "vy_rmse_at_radius": metrics.get("valid_vy_rmse_mean"),
                "wz_rmse_at_radius": metrics.get("valid_wz_rmse_mean"),
                "mean_survival_time_at_radius": metrics.get("mean_survival_time"),
                "mean_torque_norm_at_radius": metrics.get("mean_torque_norm"),
                "effective_parameters_json": metrics.get(
                    "effective_parameters", {}
                ),
                "nominal_fall_rate": nominal_metrics.get("fall_rate"),
                "nominal_vx_rmse": nominal_metrics.get("valid_vx_rmse_mean"),
                "seed_ledger_sha256": (
                    None if result is None else result.get("seed_ledger_sha256")
                ),
                "policy_sha256": (
                    record.policy_sha256
                    if record is not None
                    else (artifact.onnx_sha256 if artifact is not None else None)
                ),
                "result_key": None if record is None else record.record_sha256,
                "search_cache_keys": (
                    [] if result is None else list(result.get("cache_keys", []))
                ),
                "record_sha256": None if record is None else record.record_sha256,
            }
        )
    return rows


def aggregate_variant_axis_rows(
    config: AblationRunConfig,
    matrix_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in matrix_rows:
        grouped.setdefault(
            (str(row["variant"]), str(row["disturbance_axis"])), []
        ).append(row)

    aggregates: list[dict[str, Any]] = []
    for variant in config.variants:
        for axis in config.axes:
            rows = grouped.get((variant, axis), [])
            rows = sorted(rows, key=lambda row: int(row["policy_seed"]))
            rewards = [
                float(row["normalized_operational_radius"])
                for row in rows
                if row["normalized_operational_radius"] is not None
            ]
            raw = [
                float(row["raw_operational_radius"])
                for row in rows
                if row["raw_operational_radius"] is not None
            ]
            status_counts = {name: 0 for name in CATEGORY_ORDER}
            for row in rows:
                category = str(row["status_category"])
                status_counts[category] = status_counts.get(category, 0) + 1
            evaluated = sum(
                1 for row in rows if row["cell_state"] == "evaluated"
            )
            censored = sum(
                1 for row in rows if bool(row["upper_bound_censored"])
            )
            non_monotonic = sum(
                1 for row in rows if bool(row["monotonicity_violated"])
            )
            resolved = sum(
                1 for row in rows if bool(row["scientifically_resolved"])
            )
            aggregates.append(
                {
                    "run_id": config.profile_id,
                    "variant": variant,
                    "disturbance_axis": axis,
                    "axis_unit": rows[0]["axis_unit"] if rows else "",
                    "expected_seeds": len(config.policy_seeds),
                    "evaluated_seeds": evaluated,
                    "defined_radius_seeds": len(rewards),
                    "resolved_seeds": resolved,
                    "seed_coverage": (
                        len(rewards) / len(config.policy_seeds)
                        if config.policy_seeds
                        else 0.0
                    ),
                    "complete_seed_coverage": len(rewards)
                    == len(config.policy_seeds),
                    "mean_normalized_radius": _mean(rewards),
                    "median_normalized_radius": _median(rewards),
                    "min_normalized_radius": min(rewards) if rewards else None,
                    "max_normalized_radius": max(rewards) if rewards else None,
                    "descriptive_std_normalized_radius": _std(rewards),
                    "mean_raw_radius": _mean(raw),
                    "median_raw_radius": _median(raw),
                    "min_raw_radius": min(raw) if raw else None,
                    "max_raw_radius": max(raw) if raw else None,
                    "descriptive_std_raw_radius": _std(raw),
                    "censored_count": censored,
                    "non_monotonic_count": non_monotonic,
                    "status_counts_json": status_counts,
                    "aggregate_status": (
                        "complete_defined"
                        if rewards and len(rewards) == len(config.policy_seeds)
                        else ("partial_defined" if rewards else "unavailable")
                    ),
                    "wilson_interval_aggregation": "not_performed",
                    "seed_level_rows": rows,
                }
            )
    return aggregates


def severity_response_rows(
    records: dict[str, CellRecord],
    config: AblationRunConfig,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in planned_cells(config):
        record = records.get(key.cell_id)
        if record is None or record.result is None:
            continue
        result = record.result
        summaries = {
            round(float(item["requested_severity"]), 12): item
            for item in record.point_summaries
        }
        for point in result.get("probed_points", []):
            requested = float(point["requested_severity"])
            summary = summaries.get(round(requested, 12), {})
            metrics = dict(point.get("metrics") or {})
            decision = dict(point.get("decision") or {})
            rows.append(
                {
                    "run_id": record.run_id,
                    "cell_id": key.cell_id,
                    "variant": key.variant,
                    "policy_seed": int(key.policy_seed),
                    "axis_name": key.axis,
                    "axis_unit": result.get("axis_unit", ""),
                    "normalized_severity": float(
                        point.get("normalized_severity", 0.0)
                    ),
                    "requested_severity": requested,
                    "effective_severity": float(
                        point.get("effective_severity", requested)
                    ),
                    "decision_status": str(decision.get("status", "")),
                    "accepted": decision.get("accepted"),
                    "radius_status_of_cell": result.get("status"),
                    "n_requested": metrics.get("n_requested"),
                    "n_attempted": metrics.get("n_attempted"),
                    "n_valid": metrics.get("n_valid"),
                    "n_completed": metrics.get("n_completed"),
                    "n_falls": metrics.get("n_falls"),
                    "n_invalid": metrics.get("n_invalid"),
                    "n_missing": metrics.get("n_missing"),
                    "n_numerical_failures": metrics.get("n_numerical_failures"),
                    "n_inference_errors": metrics.get("n_inference_errors"),
                    "n_simulation_errors": metrics.get("n_simulation_errors"),
                    "fall_rate": metrics.get("fall_rate"),
                    "wilson_ci_low": metrics.get("wilson_ci_low"),
                    "wilson_ci_high": metrics.get("wilson_ci_high"),
                    "wilson_applicable": metrics.get("wilson_applicable"),
                    "mean_survival_time": metrics.get("mean_survival_time"),
                    "mean_vx": summary.get("mean_vx"),
                    "mean_vy": summary.get("mean_vy"),
                    "mean_wz": summary.get("mean_wz"),
                    "mean_commanded_vx": summary.get("mean_commanded_vx"),
                    "vx_rmse_mean": metrics.get("valid_vx_rmse_mean"),
                    "vy_rmse_mean": metrics.get("valid_vy_rmse_mean"),
                    "wz_rmse_mean": metrics.get("valid_wz_rmse_mean"),
                    "completed_vx_rmse_mean": metrics.get(
                        "completed_vx_rmse_mean"
                    ),
                    "completed_vy_rmse_mean": metrics.get(
                        "completed_vy_rmse_mean"
                    ),
                    "completed_wz_rmse_mean": metrics.get(
                        "completed_wz_rmse_mean"
                    ),
                    "mean_torque_norm": metrics.get("mean_torque_norm"),
                    "push_event_count": summary.get("push_event_count"),
                    "tracking_status": metrics.get("tracking_status"),
                    "effective_parameters_json": metrics.get(
                        "effective_parameters", {}
                    ),
                    "seed_ledger_sha256": result.get("seed_ledger_sha256"),
                    "policy_sha256": record.policy_sha256,
                    "batch_result_key": point.get("batch_result_key"),
                }
            )
    return rows


def nominal_performance_rows(
    config: AblationRunConfig,
    records: dict[str, CellRecord],
    inventory: PolicyInventory | None,
) -> list[dict[str, Any]]:
    preferences = list(config.reporting.nominal_axis_preference)
    ordered_axes = [axis for axis in preferences if axis in config.axes]
    rows: list[dict[str, Any]] = []
    for variant in config.variants:
        for seed in config.policy_seeds:
            record = None
            used_axis = None
            for axis in ordered_axes:
                candidate = records.get(
                    CellKey(variant, seed, axis).cell_id
                )
                if candidate is not None and candidate.nominal_summary is not None:
                    record = candidate
                    used_axis = axis
                    break
            artifact = None
            if inventory is not None:
                try:
                    artifact = inventory.artifact(variant, seed)
                except KeyError:
                    artifact = None
            nominal = record.nominal_summary if record is not None else None
            result = record.result if record is not None else None
            nominal_metrics = {}
            if result is not None and isinstance(result.get("nominal_metrics"), dict):
                nominal_metrics = dict(result["nominal_metrics"])
            tracking_status = (
                nominal.get("tracking_status")
                if isinstance(nominal, dict)
                else nominal_metrics.get(
                    "tracking_status", "tracking_not_evaluated"
                )
            )
            rows.append(
                {
                    "run_id": config.profile_id,
                    "policy_id": (
                        record.policy_id
                        if record is not None
                        else (artifact.policy_id if artifact is not None else "")
                    ),
                    "variant": variant,
                    "policy_seed": int(seed),
                    "policy_provenance": "fast_calibrated",
                    "nominal_axis": used_axis,
                    "n_trials": (
                        nominal.get("n_requested")
                        if isinstance(nominal, dict)
                        else nominal_metrics.get("n_requested")
                    ),
                    "n_valid": (
                        nominal.get("n_valid")
                        if isinstance(nominal, dict)
                        else nominal_metrics.get("n_valid")
                    ),
                    "n_completed": (
                        nominal.get("n_completed")
                        if isinstance(nominal, dict)
                        else nominal_metrics.get("n_completed")
                    ),
                    "n_falls": (
                        nominal.get("n_falls")
                        if isinstance(nominal, dict)
                        else nominal_metrics.get("n_falls")
                    ),
                    "mean_commanded_vx": (
                        nominal.get("mean_commanded_vx")
                        if isinstance(nominal, dict)
                        else None
                    ),
                    "mean_achieved_vx": (
                        nominal.get("mean_vx")
                        if isinstance(nominal, dict)
                        else None
                    ),
                    "mean_achieved_vy": (
                        nominal.get("mean_vy")
                        if isinstance(nominal, dict)
                        else None
                    ),
                    "mean_achieved_wz": (
                        nominal.get("mean_wz")
                        if isinstance(nominal, dict)
                        else None
                    ),
                    "vx_rmse": (
                        nominal.get("vx_rmse_mean")
                        if isinstance(nominal, dict)
                        else nominal_metrics.get("valid_vx_rmse_mean")
                    ),
                    "vy_rmse": (
                        nominal.get("vy_rmse_mean")
                        if isinstance(nominal, dict)
                        else nominal_metrics.get("valid_vy_rmse_mean")
                    ),
                    "wz_rmse": (
                        nominal.get("wz_rmse_mean")
                        if isinstance(nominal, dict)
                        else nominal_metrics.get("valid_wz_rmse_mean")
                    ),
                    "completed_vx_rmse": (
                        nominal.get("completed_vx_rmse_mean")
                        if isinstance(nominal, dict)
                        else nominal_metrics.get("completed_vx_rmse_mean")
                    ),
                    "tracking_status": tracking_status or "tracking_not_evaluated",
                    "tracking_qualified": (
                        nominal.get("tracking_qualified")
                        if isinstance(nominal, dict)
                        else nominal_metrics.get("tracking_qualified")
                    ),
                    "mean_survival_time": (
                        nominal.get("mean_survival_time")
                        if isinstance(nominal, dict)
                        else nominal_metrics.get("mean_survival_time")
                    ),
                    "forward_displacement_supported": False,
                    "forward_displacement_m": None,
                    "policy_sha256": (
                        record.policy_sha256
                        if record is not None
                        else (artifact.onnx_sha256 if artifact is not None else None)
                    ),
                }
            )
    return rows


def radius_coverage_counts(
    matrix_rows: Sequence[dict[str, Any]],
) -> dict[str, int]:
    counts = {name: 0 for name in CATEGORY_ORDER}
    for row in matrix_rows:
        counts[str(row["status_category"])] = (
            counts.get(str(row["status_category"]), 0) + 1
        )
    counts["cell_state_not_evaluated"] = sum(
        1 for row in matrix_rows if row["cell_state"] != "evaluated"
    )
    return counts


def finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None
