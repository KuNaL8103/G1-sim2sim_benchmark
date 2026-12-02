"""Deterministic CSV/JSON exports, figures, and final Markdown reporting."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

from ..disturbances.config import CANONICAL_AXES, DisturbanceConfig, load_disturbance_config
from .ablation_config import AblationRunConfig, CANONICAL_VARIANTS
from .aggregation import (
    aggregate_variant_axis_rows,
    build_radius_matrix_rows,
    nominal_performance_rows,
    radius_coverage_counts,
    severity_response_rows,
)
from .checkpoint import CellRecord
from .plots import generate_all_figures
from .policy_discovery import (
    PolicyInventory,
    default_reference_registry_path,
    external_reference_status_rows,
    project_root,
)
from .run_manifest import write_artifact_hashes, write_json_atomic
from .seed_ledger import SeedLedger
from .sensitivity import (
    baseline_summary,
    build_baseline_comparison_rows,
    build_factor_summaries,
    build_paired_sensitivity_rows,
    ranking_rows,
)

TABLE_FILES = (
    "robustness_radius_matrix.csv",
    "robustness_radius_aggregated.csv",
    "paired_sensitivity.csv",
    "dr_ablation_ranking.csv",
    "severity_response.csv",
    "nominal_performance.csv",
    "external_reference_status.csv",
    "full_dr_vs_baseline.csv",
)
FIGURE_FILES = (
    "fig1_loo_heatmap.png",
    "fig2_dr_marginal_ranking.png",
    "fig3_survival_curves_with_wilson_ci.png",
    "fig4_nominal_tracking.png",
    "fig5_observation_noise_tracking.png",
    "fig6_radius_status_coverage.png",
)


def _json_default(value: Any) -> Any:
    raise TypeError(f"non-JSON-serializable value: {type(value).__name__}")


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("refusing to serialize a non-finite CSV value")
        return f"{value:.12g}"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    return str(value)


def write_csv(
    path: str | Path,
    rows: Sequence[dict[str, Any]],
    columns: Sequence[str] | None = None,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(columns),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({name: _csv_value(row.get(name)) for name in columns})
    return output


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(
    rows: Sequence[dict[str, Any]], columns: Sequence[tuple[str, str]]
) -> str:
    header = "| " + " | ".join(label for _, label in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        body.append(
            "| "
            + " | ".join(_fmt(row.get(key)) for key, _ in columns)
            + " |"
        )
    return "\n".join([header, separator, *body])


def _matrix_markdown(
    config: AblationRunConfig,
    aggregate_rows: Sequence[dict[str, Any]],
) -> str:
    index = {
        (str(row["variant"]), str(row["disturbance_axis"])): row
        for row in aggregate_rows
    }
    header = (
        "| Variant | "
        + " | ".join(config.axes)
        + " |"
    )
    separator = "| --- | " + " | ".join("---:" for _ in config.axes) + " |"
    lines = [header, separator]
    for variant in config.variants:
        cells = []
        for axis in config.axes:
            row = index.get((variant, axis))
            if row is None or row.get("mean_normalized_radius") is None:
                cells.append("—")
                continue
            value = float(row["mean_normalized_radius"])
            symbol = ""
            if int(row.get("censored_count", 0)) > 0:
                symbol += "*"
            if int(row.get("non_monotonic_count", 0)) > 0:
                symbol += "†"
            coverage = f"{int(row.get('defined_radius_seeds', 0))}/{int(row.get('expected_seeds', 0))}"
            cells.append(f"{value:.2f}{symbol} ({coverage})")
        lines.append(f"| {variant} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _axis_findings(
    config: AblationRunConfig,
    matrix_rows: Sequence[dict[str, Any]],
    severity_rows: Sequence[dict[str, Any]],
) -> list[str]:
    findings: list[str] = []
    for axis in config.axes:
        rows = [row for row in matrix_rows if row["disturbance_axis"] == axis]
        statuses = [str(row["radius_status"]) for row in rows]
        censored = sum(1 for row in rows if row["upper_bound_censored"])
        non_mono = sum(1 for row in rows if row["monotonicity_violated"])
        nominal_failed = sum(
            1 for status in statuses if status.startswith("nominal")
        )
        invalid = sum(
            1 for status in statuses if status in ("invalid_nominal_batch", "invalid_evaluation")
        )
        indeterminate = sum(1 for status in statuses if status == "indeterminate")
        axis_points = [
            row for row in severity_rows if row["axis_name"] == axis
        ]
        max_push_events = max(
            (
                int(row["push_event_count"] or 0)
                for row in axis_points
                if row.get("push_event_count") is not None
            ),
            default=0,
        )
        max_fall_rate = max(
            (
                float(row["fall_rate"])
                for row in axis_points
                if row["fall_rate"] is not None
            ),
            default=None,
        )
        text = (
            f"- **{axis}**: {len(rows)} evaluated cells; "
            f"{censored} upper-bound censored, {non_mono} non-monotonic, "
            f"{nominal_failed} nominal-failure, {invalid} invalid, "
            f"{indeterminate} indeterminate."
        )
        if axis == "push_impulse_mps":
            text += (
                f" Maximum recorded push events in any probed episode: "
                f"{max_push_events}. A four-second episode reaches the first "
                "scheduled event at 1.0 s; episodes ending earlier are not "
                "push-tolerance evidence."
            )
        if axis == "obs_noise_scale":
            noise_rows = [
                row
                for row in axis_points
                if row["wz_rmse_mean"] is not None
            ]
            if noise_rows:
                max_yaw = max(float(row["wz_rmse_mean"]) for row in noise_rows)
                min_yaw = min(float(row["wz_rmse_mean"]) for row in noise_rows)
                text += (
                    f" Yaw RMSE across observed noise points spans "
                    f"{min_yaw:.3f}–{max_yaw:.3f} rad/s."
                )
            text += (
                " Survival and yaw tracking are separate endpoints; a zero "
                "fall count does not imply preserved tracking."
            )
        if max_fall_rate is not None:
            text += f" Maximum observed fall rate at any probed point: {max_fall_rate:.3f}."
        findings.append(text)
    return findings


def _sensitivity_conclusion(ranking: Sequence[dict[str, Any]]) -> str:
    complete = [
        row
        for row in ranking
        if row.get("mean_cross_axis_paired_difference") is not None
    ]
    if not complete:
        return (
            "No factor has complete seven-axis paired operational-score coverage "
            "in this run. A cross-axis descriptive ranking is therefore not "
            "available; on-axis summaries are reported separately and are not "
            "directly comparable across factors."
        )
    values = [float(row["mean_cross_axis_paired_difference"]) for row in complete]
    resolution = float(complete[0].get("resolution", 0.05))
    if max(values) - min(values) <= resolution:
        return (
            "All complete-factor paired differences are within the declared "
            "search-resolution threshold. The experiment does not establish a "
            "meaningful descriptive ranking among these factors."
        )
    ties = [
        row
        for row in complete
        if row.get("cross_axis_rank_tie_within_resolution")
    ]
    if ties:
        return (
            "A cross-axis descriptive ordering is computable, but at least one "
            "adjacent comparison is a resolution-limited tie. Tied factors must "
            "not be presented as a resolved physical ordering."
        )
    return (
        "A cross-axis descriptive ordering of measured operational scores is "
        "computable. It is not a statistical-significance ranking and is not "
        "causal training-factor attribution."
    )


def _nominal_conclusion(nominal_rows: Sequence[dict[str, Any]]) -> str:
    achieved = [
        float(row["mean_achieved_vx"])
        for row in nominal_rows
        if row.get("mean_achieved_vx") is not None
    ]
    commanded = [
        float(row["mean_commanded_vx"])
        for row in nominal_rows
        if row.get("mean_commanded_vx") is not None
    ]
    rmse = [
        float(row["vx_rmse"])
        for row in nominal_rows
        if row.get("vx_rmse") is not None
    ]
    if not achieved:
        return "Nominal achieved-velocity data were unavailable for this run."
    mean_achieved = sum(achieved) / len(achieved)
    mean_commanded = sum(commanded) / len(commanded) if commanded else None
    mean_rmse = sum(rmse) / len(rmse) if rmse else None
    return (
        f"Across {len(achieved)} calibrated policies, mean achieved forward "
        f"velocity was {mean_achieved:.4f} m/s"
        + (
            f" under a mean commanded {mean_commanded:.4f} m/s"
            if mean_commanded is not None
            else ""
        )
        + (
            f", with mean forward RMSE {mean_rmse:.4f} m/s"
            if mean_rmse is not None
            else ""
        )
        + ". This is balance-controller behavior, not accurate velocity tracking."
    )


def _external_rows(
    inventory: PolicyInventory | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if inventory is not None:
        payload = inventory.registry_payload
    else:
        path = default_reference_registry_path()
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            payload = {}
    rows = external_reference_status_rows(payload)
    strongest = next(
        (
            row
            for row in rows
            if row["candidate_id"] == "unitree_rl_lab_g1_23dof_velocity_v0"
        ),
        None,
    )
    status = {
        "genuine_reference_status": (
            "blocked_no_compatible_artifact"
            if not any(
                row["compatibility_status"]
                in ("compatible", "compatible_with_explicit_adapter")
                and row["artifact_available"]
                for row in rows
            )
            else "compatible_candidate_available_not_executed"
        ),
        "candidates_audited": len(rows),
        "strongest_candidate": strongest,
        "synthetic_fixtures_included": False,
        "cross_engine_claim_supported": False,
    }
    return rows, status


def generate_report_bundle(
    config: AblationRunConfig,
    manifest: dict[str, Any],
    records: dict[str, CellRecord],
    *,
    table_dir: str | Path,
    figure_dir: str | Path,
    report_dir: str | Path,
    manifest_dir: str | Path,
    ledger_dir: str | Path,
    allow_incomplete: bool,
    inventory: PolicyInventory | None = None,
    disturbance_config: DisturbanceConfig | None = None,
    execution_summary: dict[str, Any] | None = None,
    verification_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate all tables/figures/report and return a summary of artifacts."""
    disturbance_config = (
        disturbance_config
        if disturbance_config is not None
        else load_disturbance_config()
    )
    tables = Path(table_dir)
    figures = Path(figure_dir)
    reports = Path(report_dir)
    manifests = Path(manifest_dir)
    ledgers = Path(ledger_dir)
    for directory in (tables, figures, reports, manifests, ledgers):
        directory.mkdir(parents=True, exist_ok=True)

    matrix_rows = build_radius_matrix_rows(
        config, inventory, records, disturbance_config
    )
    aggregate_rows = aggregate_variant_axis_rows(config, matrix_rows)
    paired_rows = build_paired_sensitivity_rows(config, matrix_rows)
    factor_summaries = build_factor_summaries(config, paired_rows)
    ranking = ranking_rows(config, factor_summaries)
    baseline_rows = build_baseline_comparison_rows(config, matrix_rows)
    baseline = baseline_summary(config, baseline_rows)
    severity_rows = severity_response_rows(records, config)
    nominal_rows = nominal_performance_rows(config, records, inventory)
    external_rows, external_status = _external_rows(inventory)
    coverage = radius_coverage_counts(matrix_rows)

    evaluated = sum(
        1 for row in matrix_rows if row["cell_state"] == "evaluated"
    )
    complete = evaluated == len(matrix_rows)
    if not complete and not allow_incomplete:
        raise ValueError(
            f"run is incomplete ({evaluated}/{len(matrix_rows)} cells); pass "
            "--allow-incomplete-report to generate an explicitly labeled "
            "partial report"
        )

    execution_summary = dict(execution_summary or {})
    summary = {
        "schema_version": "1.0",
        "run_id": manifest["run_id"],
        "manifest_digest": manifest["manifest_digest"],
        "profile_id": config.profile_id,
        "scope": config.scope,
        "label": config.label,
        "planned_policy_axis_cells": len(matrix_rows),
        "evaluated_policy_axis_cells": evaluated,
        "missing_policy_axis_cells": len(matrix_rows) - evaluated,
        "aggregated_variant_axis_cells": len(aggregate_rows),
        "planned_paired_comparisons": len(paired_rows),
        "computed_paired_comparisons": sum(
            1 for row in paired_rows if row["comparison_status"] == "computed"
        ),
        "status_counts": coverage,
        "scientifically_resolved_cells": sum(
            1 for row in matrix_rows if row["scientifically_resolved"]
        ),
        "censored_cells": sum(
            1 for row in matrix_rows if row["upper_bound_censored"]
        ),
        "non_monotonic_cells": sum(
            1 for row in matrix_rows if row["monotonicity_violated"]
        ),
        "nominal_failed_cells": coverage.get("nominal_failed", 0),
        "invalid_cells": coverage.get("invalid", 0),
        "indeterminate_cells": coverage.get("indeterminate", 0),
        "budget_exhausted_cells": coverage.get("budget_exhausted", 0),
        "protocol": {
            "preset": config.preset,
            "n_trials": config.n_trials,
            "duration_sec": config.duration_sec,
            "scenario_profile": config.scenario_profile.name,
            "master_seed": config.master_seed,
            "acceptance_mode": config.acceptance_mode,
            "max_fall_rate": config.max_fall_rate,
            "confidence": config.confidence,
            "search": config.search.model_dump(mode="json"),
            "tracking_status": (
                "tracking_not_evaluated"
                if config.tracking_thresholds is None
                else "tracking_configured"
            ),
        },
        "run_completeness": "complete" if complete else "incomplete",
        "partial_report": not complete,
        "reference_policy_status": external_status,
        "cache": {
            "hits": int(execution_summary.get("cache_hits", 0) or 0),
            "misses": int(execution_summary.get("cache_misses", 0) or 0),
            "simulator_episodes_executed": int(
                execution_summary.get("simulator_episodes_executed", 0) or 0
            ),
            "total_simulator_episodes_in_run": int(
                execution_summary.get("total_simulator_episodes_in_run", 0) or 0
            ),
        },
        "execution": {
            "runtime_sec": execution_summary.get("runtime_sec"),
            "budget_limited": bool(
                execution_summary.get("budget_limited", False)
            ),
            "budget_stop_reason": execution_summary.get("budget_stop_reason"),
            "invocation_count": execution_summary.get("invocation_count"),
            "cells_completed_this_invocation": execution_summary.get(
                "cells_completed_this_invocation"
            ),
            "last_simulator_execution_cells_completed": execution_summary.get(
                "last_simulator_execution_cells_completed"
            ),
            "runtime_sec_scope": execution_summary.get("runtime_sec_scope"),
            "simulator_episodes_executed_this_invocation": int(
                execution_summary.get(
                    "invocation_simulator_episodes_executed", 0
                )
                or 0
            ),
            "cache_hits_this_invocation": int(
                execution_summary.get("invocation_cache_hits", 0) or 0
            ),
            "cache_misses_this_invocation": int(
                execution_summary.get("invocation_cache_misses", 0) or 0
            ),
            "replay_invocation": bool(
                execution_summary.get("replay_invocation", False)
            ),
        },
        "nominal_summary": {
            "policies": len(nominal_rows),
            "mean_achieved_vx_mps": (
                sum(
                    float(row["mean_achieved_vx"])
                    for row in nominal_rows
                    if row["mean_achieved_vx"] is not None
                )
                / max(
                    1,
                    sum(
                        1
                        for row in nominal_rows
                        if row["mean_achieved_vx"] is not None
                    ),
                )
                if any(
                    row["mean_achieved_vx"] is not None
                    for row in nominal_rows
                )
                else None
            ),
            "tracking_status_counts": {
                status: sum(
                    1
                    for row in nominal_rows
                    if row["tracking_status"] == status
                )
                for status in sorted(
                    {str(row["tracking_status"]) for row in nominal_rows}
                )
            },
        },
        "factor_ranking": [
            {
                "factor": row["factor"],
                "descriptive_rank": row["descriptive_rank"],
                "on_axis_rank": row["on_axis_rank"],
                "cross_axis_rank": row["cross_axis_rank"],
                "ranking_basis": row["ranking_basis"],
                "interpretation_status": row["interpretation_status"],
                "mean_on_axis_paired_difference": row[
                    "mean_on_axis_paired_difference"
                ],
                "mean_cross_axis_paired_difference": row[
                    "mean_cross_axis_paired_difference"
                ],
            }
            for row in ranking
        ],
        "baseline_comparison": baseline,
        "external_reference_status": external_status,
        "artifacts": {
            "tables": [str(tables / name) for name in TABLE_FILES],
            "figures": [str(figures / name) for name in FIGURE_FILES],
            "report": str(reports / "ABLATION_REPORT.md"),
            "manifests": [
                str(manifests / "run_manifest.json"),
                str(manifests / "artifact_hashes.json"),
            ],
            "ledgers": [str(ledgers / f"{axis}.json") for axis in config.axes],
        },
    }

    # Ledgers are generated from the frozen profile and must remain independent
    # of policy identity and severity.
    ledger_index = []
    for axis in config.axes:
        protocol = config.evaluation_protocol(axis)
        spec = disturbance_config.axis(axis)
        ledger = SeedLedger.from_protocol(protocol, spec, severity=0.0)
        path = ledger.export_json(ledgers / f"{axis}.json")
        ledger_index.append(
            {
                "axis_name": axis,
                "ledger_sha256": ledger.ledger_sha256,
                "n_trials": len(ledger),
                "path": f"{axis}.json",
            }
        )
    write_json_atomic(
        ledgers / "index.json",
        {"run_id": manifest["run_id"], "ledgers": ledger_index},
    )

    write_csv(
        tables / "robustness_radius_matrix.csv",
        matrix_rows,
        columns=[
            "run_id",
            "cell_id",
            "policy_id",
            "variant",
            "policy_seed",
            "policy_provenance",
            "disturbance_axis",
            "axis_unit",
            "severity_min",
            "severity_max",
            "cell_state",
            "radius_status",
            "status_category",
            "scientifically_resolved",
            "radius_defined",
            "raw_operational_radius",
            "normalized_operational_radius",
            "reported_normalized_radius",
            "last_passing_severity",
            "first_failing_severity",
            "search_bracket_width",
            "upper_bound_censored",
            "monotonicity_violated",
            "nominal_passed",
            "nominal_tracking_status",
            "fall_rate_at_radius",
            "n_falls_at_radius",
            "n_valid_at_radius",
            "wilson_ci_low_at_radius",
            "wilson_ci_high_at_radius",
            "wilson_applicable_at_radius",
            "vx_rmse_at_radius",
            "vy_rmse_at_radius",
            "wz_rmse_at_radius",
            "mean_survival_time_at_radius",
            "mean_torque_norm_at_radius",
            "effective_parameters_json",
            "nominal_fall_rate",
            "nominal_vx_rmse",
            "seed_ledger_sha256",
            "policy_sha256",
            "result_key",
            "search_cache_keys",
            "record_sha256",
        ],
    )
    write_csv(
        tables / "robustness_radius_aggregated.csv",
        aggregate_rows,
        columns=[
            "run_id",
            "variant",
            "disturbance_axis",
            "axis_unit",
            "expected_seeds",
            "evaluated_seeds",
            "defined_radius_seeds",
            "resolved_seeds",
            "seed_coverage",
            "complete_seed_coverage",
            "mean_normalized_radius",
            "median_normalized_radius",
            "min_normalized_radius",
            "max_normalized_radius",
            "descriptive_std_normalized_radius",
            "mean_raw_radius",
            "median_raw_radius",
            "min_raw_radius",
            "max_raw_radius",
            "descriptive_std_raw_radius",
            "censored_count",
            "non_monotonic_count",
            "status_counts_json",
            "aggregate_status",
            "wilson_interval_aggregation",
        ],
    )
    write_csv(
        tables / "paired_sensitivity.csv",
        paired_rows,
        columns=[
            "run_id",
            "factor",
            "loo_variant",
            "primary_matched_axis",
            "axis_name",
            "is_primary_axis",
            "policy_seed",
            "full_dr_status",
            "loo_status",
            "full_dr_normalized_radius",
            "loo_normalized_radius",
            "delta_radius_full_minus_loo",
            "retention_percent_loo_over_full",
            "comparison_status",
            "full_dr_censored",
            "loo_censored",
            "either_censored",
            "full_dr_non_monotonic",
            "loo_non_monotonic",
            "search_resolution",
            "full_dr_raw_radius",
            "loo_raw_radius",
            "axis_unit",
            "seed_ledger_sha256",
        ],
    )
    write_csv(
        tables / "dr_ablation_ranking.csv",
        ranking,
        columns=[
            "factor",
            "loo_variant",
            "primary_matched_axis",
            "mean_on_axis_paired_difference",
            "median_on_axis_paired_difference",
            "std_on_axis_descriptive",
            "mean_cross_axis_paired_difference",
            "median_cross_axis_paired_difference",
            "std_cross_axis_descriptive",
            "valid_on_axis_pairs",
            "expected_on_axis_pairs",
            "valid_cross_axis_seed_scores",
            "expected_cross_axis_seed_scores",
            "axis_coverage",
            "censored_pair_count",
            "on_axis_rank",
            "cross_axis_rank",
            "descriptive_rank",
            "ranking_basis",
            "interpretation_status",
            "negative_difference_count",
            "zero_difference_count",
            "positive_difference_count",
            "resolution",
            "content_label",
            "key_takeaway",
        ],
    )
    write_csv(
        tables / "severity_response.csv",
        severity_rows,
        columns=[
            "run_id",
            "cell_id",
            "variant",
            "policy_seed",
            "axis_name",
            "axis_unit",
            "normalized_severity",
            "requested_severity",
            "effective_severity",
            "decision_status",
            "accepted",
            "radius_status_of_cell",
            "n_requested",
            "n_attempted",
            "n_valid",
            "n_completed",
            "n_falls",
            "n_invalid",
            "n_missing",
            "n_numerical_failures",
            "n_inference_errors",
            "n_simulation_errors",
            "fall_rate",
            "wilson_ci_low",
            "wilson_ci_high",
            "wilson_applicable",
            "mean_survival_time",
            "mean_vx",
            "mean_vy",
            "mean_wz",
            "mean_commanded_vx",
            "vx_rmse_mean",
            "vy_rmse_mean",
            "wz_rmse_mean",
            "completed_vx_rmse_mean",
            "completed_vy_rmse_mean",
            "completed_wz_rmse_mean",
            "mean_torque_norm",
            "push_event_count",
            "tracking_status",
            "effective_parameters_json",
            "seed_ledger_sha256",
            "policy_sha256",
            "batch_result_key",
        ],
    )
    write_csv(
        tables / "nominal_performance.csv",
        nominal_rows,
        columns=[
            "run_id",
            "policy_id",
            "variant",
            "policy_seed",
            "policy_provenance",
            "nominal_axis",
            "n_trials",
            "n_valid",
            "n_completed",
            "n_falls",
            "mean_commanded_vx",
            "mean_achieved_vx",
            "mean_achieved_vy",
            "mean_achieved_wz",
            "vx_rmse",
            "vy_rmse",
            "wz_rmse",
            "completed_vx_rmse",
            "tracking_status",
            "tracking_qualified",
            "mean_survival_time",
            "forward_displacement_supported",
            "forward_displacement_m",
            "policy_sha256",
        ],
    )
    write_csv(
        tables / "external_reference_status.csv",
        external_rows,
        columns=[
            "candidate_id",
            "source_url",
            "source_revision",
            "artifact_path",
            "artifact_sha256",
            "training_framework",
            "training_backend",
            "robot_model",
            "source_observation_dim",
            "source_action_dim",
            "compatibility_status",
            "artifact_available",
            "upstream_artifact_recorded",
            "artifact_sha256_recorded",
            "provenance_status",
            "morphology_compatibility",
            "joint_compatibility",
            "supported_axes",
            "evaluation_available",
            "blocker_reason",
            "synthetic_fixture",
        ],
    )
    write_csv(
        tables / "full_dr_vs_baseline.csv",
        baseline_rows,
        columns=[
            "axis_name",
            "policy_seed",
            "full_dr_normalized_radius",
            "baseline_none_normalized_radius",
            "delta_full_minus_baseline",
            "comparison_status",
            "either_censored",
        ],
    )
    write_json_atomic(tables / "run_summary.json", summary)

    figure_paths = generate_all_figures(
        config,
        aggregate_rows,
        ranking,
        severity_rows,
        nominal_rows,
        matrix_rows,
        figures,
    )
    write_json_atomic(
        manifests / "run_manifest.json",
        manifest,
    )

    report_text = _render_report(
        config=config,
        manifest=manifest,
        summary=summary,
        matrix_rows=matrix_rows,
        aggregate_rows=aggregate_rows,
        paired_rows=paired_rows,
        ranking=ranking,
        baseline=baseline,
        baseline_rows=baseline_rows,
        severity_rows=severity_rows,
        nominal_rows=nominal_rows,
        external_rows=external_rows,
        external_status=external_status,
        verification_metadata=verification_metadata or {},
        complete=complete,
        docs_link=_docs_link(reports),
    )
    report_path = reports / "ABLATION_REPORT.md"
    report_path.write_text(report_text, encoding="utf-8")
    write_json_atomic(
        reports / "report_status.json",
        {
            "run_id": manifest["run_id"],
            "complete": complete,
            "partial_report": not complete,
            "generated_from_saved_cells": True,
            "report_path": str(report_path),
        },
    )

    summary["artifacts"]["figures"] = [str(path) for path in figure_paths]
    summary["figures_traceable_to_tables"] = True
    write_json_atomic(tables / "run_summary.json", summary)

    published_paths: list[Path] = []
    for directory in (tables, figures, reports, manifests, ledgers):
        for path in directory.rglob("*"):
            if path.is_file() and path.name != "artifact_hashes.json":
                published_paths.append(path)
    write_artifact_hashes(
        published_paths,
        manifests / "artifact_hashes.json",
        base_dir=report_dir.parent,
    )

    summary["artifacts"]["figures"] = [str(path) for path in figure_paths]
    summary["figures_traceable_to_tables"] = True
    return {
        "summary": summary,
        "matrix_rows": matrix_rows,
        "aggregate_rows": aggregate_rows,
        "paired_rows": paired_rows,
        "ranking": ranking,
        "severity_rows": severity_rows,
        "nominal_rows": nominal_rows,
        "external_rows": external_rows,
        "baseline_rows": baseline_rows,
        "baseline": baseline,
        "figure_paths": figure_paths,
        "report_path": report_path,
    }


def _docs_link(report_dir: Path) -> str:
    import os

    target = project_root() / "docs" / "ISAAC_REFERENCE.md"
    return os.path.relpath(target, report_dir.resolve())


def _render_report(
    *,
    config: AblationRunConfig,
    manifest: dict[str, Any],
    summary: dict[str, Any],
    matrix_rows: Sequence[dict[str, Any]],
    aggregate_rows: Sequence[dict[str, Any]],
    paired_rows: Sequence[dict[str, Any]],
    ranking: Sequence[dict[str, Any]],
    baseline: dict[str, Any],
    baseline_rows: Sequence[dict[str, Any]],
    severity_rows: Sequence[dict[str, Any]],
    nominal_rows: Sequence[dict[str, Any]],
    external_rows: Sequence[dict[str, Any]],
    external_status: dict[str, Any],
    verification_metadata: dict[str, Any],
    complete: bool,
    docs_link: str,
) -> str:
    partial_banner = ""
    if not complete:
        partial_banner = (
            "> **PARTIAL RUN — NOT A COMPLETE SEVEN-VARIANT MATRIX.**\n"
            f"> Evaluated {summary['evaluated_policy_axis_cells']} of "
            f"{summary['planned_policy_axis_cells']} planned policy-axis cells. "
            "Do not cite this report as the complete Task 10 ablation.\n\n"
        )
    quick_banner = ""
    if config.scope == "partial_integration_run":
        quick_banner = (
            "> **QUICK INTEGRATION PROFILE.** This is a deliberately small "
            "end-to-end orchestration verification run, not the primary "
            "experimental matrix.\n\n"
        )

    verification = verification_metadata
    test_count = verification.get("regression_test_count", "see tracked docs")
    test_runtime = verification.get("regression_runtime_sec")
    parity = verification.get("golden_trace_parity", {})
    parity_text = (
        f"Teacher observation error {parity.get('teacher_obs_max_abs_error', 'n/a')}; "
        f"maximum teacher action error "
        f"{parity.get('teacher_action_max_abs_error', 'n/a')}; "
        f"maximum closed-loop observation/action error "
        f"{parity.get('closed_loop_max_abs_error', 'n/a')} at tolerance "
        f"{parity.get('atol', 'n/a')}."
        if parity
        else "Golden-trace parity evidence is recorded in the tracked "
        "`artifacts/golden_traces/` summaries and `docs/ARCHITECTURE.md`."
    )

    nominal_conclusion = _nominal_conclusion(nominal_rows)
    sensitivity_conclusion = _sensitivity_conclusion(ranking)

    top_nominal = sorted(
        [
            row
            for row in nominal_rows
            if row.get("mean_achieved_vx") is not None
        ],
        key=lambda row: float(row["mean_achieved_vx"]),
        reverse=True,
    )[:5]

    ranking_table = _markdown_table(
        ranking,
        [
            ("factor", "Factor"),
            ("loo_variant", "LOO variant"),
            ("primary_matched_axis", "Primary axis"),
            ("mean_on_axis_paired_difference", "Mean on-axis Δ"),
            ("mean_cross_axis_paired_difference", "Mean cross-axis Δ"),
            ("axis_coverage", "Axis coverage"),
            ("descriptive_rank", "Rank"),
            ("interpretation_status", "Status"),
        ],
    )
    nominal_table = _markdown_table(
        nominal_rows,
        [
            ("variant", "Variant"),
            ("policy_seed", "Seed"),
            ("mean_commanded_vx", "Commanded vx (m/s)"),
            ("mean_achieved_vx", "Achieved vx (m/s)"),
            ("vx_rmse", "vx RMSE (m/s)"),
            ("vy_rmse", "vy RMSE (m/s)"),
            ("wz_rmse", "wz RMSE (rad/s)"),
            ("n_falls", "Falls"),
            ("tracking_status", "Tracking status"),
        ],
    )
    external_table = _markdown_table(
        external_rows,
        [
            ("candidate_id", "Candidate"),
            ("source_revision", "Revision"),
            ("training_backend", "Backend"),
            ("compatibility_status", "Compatibility"),
            ("artifact_available", "Local artifact"),
            ("upstream_artifact_recorded", "Upstream artifact"),
            ("evaluation_available", "Evaluated"),
            ("blocker_reason", "Blocker"),
        ],
    )
    paired_table = _markdown_table(
        [
            row
            for row in paired_rows
            if row["is_primary_axis"]
        ],
        [
            ("factor", "Factor"),
            ("policy_seed", "Seed"),
            ("full_dr_normalized_radius", "full_dr score"),
            ("loo_normalized_radius", "LOO score"),
            ("delta_radius_full_minus_loo", "Δ"),
            ("retention_percent_loo_over_full", "Retention %"),
            ("comparison_status", "Status"),
            ("either_censored", "Censored"),
        ],
    )
    axis_findings = _axis_findings(config, matrix_rows, severity_rows)
    matrix_markdown = _matrix_markdown(config, aggregate_rows)
    policy_hash_table = _markdown_table(
        manifest["scientific_identity"]["policies"]["artifacts"],
        [
            ("variant_name", "Variant"),
            ("policy_seed", "Seed"),
            ("onnx_sha256", "ONNX SHA-256"),
            ("sidecar_sha256", "Sidecar SHA-256"),
        ],
    )
    ledger_table = _markdown_table(
        [
            {
                "axis": axis,
                "ledger_sha256": digest,
            }
            for axis, digest in manifest["scientific_identity"][
                "seed_ledger_digests"
            ].items()
        ],
        [("axis", "Axis"), ("ledger_sha256", "Ledger SHA-256")],
    )

    top_achieved_line = ""
    if top_nominal:
        top = top_nominal[0]
        top_achieved_line = (
            f"The highest mean achieved forward velocity in this run was "
            f"{_fmt(top['mean_achieved_vx'], 4)} m/s "
            f"({top['variant']}, seed {top['policy_seed']})."
        )

    rank_values = [
        float(row["mean_cross_axis_paired_difference"])
        for row in ranking
        if row.get("mean_cross_axis_paired_difference") is not None
    ]
    rank_text = (
        "No complete cross-axis ranking was available."
        if not rank_values
        else "Cross-axis descriptive differences range from "
        f"{min(rank_values):+.4f} to {max(rank_values):+.4f}."
    )

    report = f"""# Task 10 — Calibrated-Family Robustness Ablation Report

{partial_banner}{quick_banner}## 1. Executive summary

**Original research objective.** The project was designed to ask which
training-time domain randomizations most reduce Unitree G1 locomotion-policy
performance degradation when physics changes, and by how much.

**What this run can answer.** The available 21 ONNX artifacts are deterministic
`fast_calibrated` balance controllers, not independently RL-trained LOO
policies. This report therefore answers only the narrower question: *how do the
seven calibrated G1 controller configurations differ in survival robustness and
velocity-tracking performance under seven controlled disturbance mechanisms?*

**Scope.** Profile `{config.profile_id}` (`{config.scope}`):
{len(config.variants)} variants × {len(config.policy_seeds)} calibrated policy
seeds × {len(config.axes)} axes = {summary['planned_policy_axis_cells']} planned
policy-axis cells. Evaluated in this report:
{summary['evaluated_policy_axis_cells']}; missing:
{summary['missing_policy_axis_cells']}. The run is
**{summary['run_completeness']}**.

**Main measured findings.**

- {nominal_conclusion}
- {top_achieved_line}
- {rank_text}
- {sensitivity_conclusion}
- {summary['censored_cells']} cells were upper-bound censored,
  {summary['non_monotonic_cells']} were non-monotonic,
  {summary['nominal_failed_cells']} failed at nominal severity, and
  {summary['invalid_cells']} were invalid/infrastructure failures. Censored
  scores are bounded-domain operational scores, not exact physical limits.

**Most important limitations.** The original causal DR-attribution question
remains unresolved. Eight-trial empirical acceptance is exploratory; pointwise
Wilson intervals are not simultaneous; policy seeds are calibration seeds, not
RL-training replicates; and no genuine compatible external policy or matched
PhysX evidence is available.

## 2. System architecture

The benchmark composes:

1. A self-contained 23-DoF Unitree G1 MJCF with a floating pelvis and canonical
   23-joint order.
2. A versioned 78-D observation / 23-D action contract and contract-owned PD
   law.
3. Deterministic single-thread CPU ONNX Runtime inference.
4. A 1 kHz MuJoCo / 50 Hz policy lockstep loop.
5. Golden-trace teacher-forced and closed-loop parity verification.
6. Seven configurable physical disturbance mechanisms.
7. A deterministic common-random-number seed ledger.
8. Valid/invalid episode classification, Wilson intervals, empirical/Wilson
   acceptance, and a grid-screened robustness-radius solver.
9. SHA-256 content-addressed episode/batch/search caching.
10. A resumable Task 10 matrix orchestrator with scientific run identity,
    atomic checkpoints, aggregation, paired sensitivity, CSV/JSON export,
    Matplotlib figures, and this report.
11. A provenance-aware external-policy adapter, kept as a separate evidence
    group.

Quantitative results in this report come **only** from the deterministic Python
lockstep path. ROS 2 Jazzy Graph Mode is an integration/demonstration interface.

## 3. Experimental methodology

| Item | Value |
| --- | --- |
| Profile | `{config.profile_id}` ({config.scope}) |
| Variants | {", ".join(config.variants)} |
| Calibration seeds | {", ".join(str(seed) for seed in config.policy_seeds)} |
| Disturbance axes | {", ".join(config.axes)} |
| Base Task 8 preset | `{config.preset}` |
| Trials per severity | {config.n_trials} |
| Requested horizon | {config.duration_sec:g} s |
| Scenario profile | `{config.scenario_profile.name}` |
| Command bounds | vx {config.scenario_profile.command_bounds.vx if config.scenario_profile.command_bounds else config.scenario_profile.fixed_command}, vy {config.scenario_profile.command_bounds.vy if config.scenario_profile.command_bounds else "n/a"}, wz {config.scenario_profile.command_bounds.wz if config.scenario_profile.command_bounds else "n/a"} |
| Initial state | `{config.scenario_profile.initial_state_strategy}` |
| Master seed | {config.master_seed} |
| Acceptance | `{config.acceptance_mode}`, max fall rate {config.max_fall_rate:g}, confidence {config.confidence:g} |
| Screening points | {config.search.screening_points} |
| Search tolerance | {config.search.tol:g} normalized |
| Max refinement iterations | {config.search.max_iterations} |
| Max unique evaluations per search | {config.search.max_evaluations} |
| Tracking qualification | {"not evaluated (no thresholds configured)" if config.tracking_thresholds is None else "configured"} |

The radius is the last **confirmed passing requested severity**. The first
failing severity and bracket width are reported separately. The search is over
normalized severity `u = (s - s_min) / (s_max - s_min)` but every result is
converted back to the axis's physical unit. An upper-bound-censored result means
the tested maximum passed; it does not identify the true physical limit.

A physical fall is a valid outcome. Numerical, inference, simulation, and
infrastructure failures are invalid trials and are never silently converted to
policy failures or zero radii.

## 4. Verification evidence

- Regression suite: **{test_count}** tests
  {f"in {float(test_runtime):.2f} s" if test_runtime else ""}.
- Golden-trace parity: {parity_text}
- Original policy artifacts, metadata sidecars, canonical contract, MJCF assets,
  and tracked golden traces are hashed in the run manifest and checked by the
  repository test suite.
- Scenario pairing: commands, command/initial-state/episode seeds are
  independent of policy identity and severity; the disturbance stream is
  domain-separated by axis and severity-independent.
- Cache replay: episode/batch/search keys are content-addressed and integrity
  checked. Task 10 verification reruns a completed run with zero new simulator
  episodes for valid completed work.
- External adapter: synthetic fixtures exercise mapping, history, reset, cache,
  statistical, and ROS integration. **Synthetic fixture parity is software
  verification, not source-engine physics parity or genuine policy transfer.**

## 5. Nominal locomotion behavior

{nominal_conclusion}

{nominal_table}

![Nominal velocity tracking](../figures/fig4_nominal_tracking.png)

Survival at nominal severity is not evidence of accurate locomotion. The
nominal table reports the achieved linear and angular velocities separately;
m/s and rad/s are never averaged together. Tracking qualification is
`tracking_not_evaluated` unless explicit thresholds were configured and
evaluated.

## 6. Complete robustness matrix

Matrix cells are mean normalized operational scores over defined seed-level
radii. Parentheses show defined seeds / expected seeds.

Symbols: `*` at least one upper-bound-censored seed result; `†` non-monotonic
response; `—` unavailable/undefined. Raw physical radii and units are in
`../tables/robustness_radius_matrix.csv`; descriptive aggregates are in
`../tables/robustness_radius_aggregated.csv`.

{matrix_markdown}

![Calibrated-family robustness heatmap](../figures/fig1_loo_heatmap.png)

Status coverage in this run: {json.dumps(summary['status_counts'], sort_keys=True)}.

A censored normalized score of `1.0` means the maximum **tested** severity
passed. It does not mean the true friction, delay, or noise tolerance equals the
tested maximum.

## 7. Paired calibrated-controller sensitivity

These are matched-seed descriptive differences:

`delta = normalized_radius_full_dr - normalized_radius_loo`.

Positive values mean the full-DR-labelled calibrated configuration achieved a
larger reported operational radius. Negative values are retained. Zero is a tie
at the tested resolution. These are **not causal estimates of removing a
training-time randomization**.

### On-axis matched pairs

{paired_table}

### Factor ranking table

{ranking_table}

{sensitivity_conclusion}

Equal axis weighting in the cross-axis score is a declared reporting convention,
not a validated physical importance weighting. A complete cross-axis score
requires all seven axes and matched seeds; when coverage is incomplete the
complete score is unavailable and is not silently renormalized over favorable
axes.

### full_dr versus baseline_none

This is a separate descriptive comparison, not one of the five LOO factor
contrasts. Mean matched-seed difference:
{_fmt(baseline['mean_paired_difference'], 4)} across
{baseline['n_valid_pairs']} defined axis/seed pairs; complete seven-axis score:
{_fmt(baseline['mean_complete_seven_axis_score'], 4)} over
{baseline['n_complete_seed_scores']} seeds. No assertion is made that full DR
must outperform baseline.

![Paired sensitivity ranking](../figures/fig2_dr_marginal_ranking.png)

## 8. Disturbance-response analysis

{chr(10).join(axis_findings)}

![Fall-rate response with Wilson intervals](../figures/fig3_survival_curves_with_wilson_ci.png)

![Observation-noise tracking](../figures/fig5_observation_noise_tracking.png)

Common-grid comparisons use the planned screening severities. Adaptive
refinement points are retained in `../tables/severity_response.csv` but are not
silently smoothed into a response curve. If nominal failure terminated a
search, the remaining severity points are not evaluated and are not
interpolated.

## 9. External-policy compatibility and cross-engine evidence

Seven external candidates were audited. The strongest is
`unitree_rl_lab_g1_23dof_velocity_v0` at revision
`f6937d0c8276d5070d9f93da2be0cfa6d2929d87`. Its source morphology uses waist
yaw + wrist roll, while this benchmark uses waist yaw/roll/pitch and no wrists;
only 21 of 23 joint names match. Source/target actuator gains also differ
materially.

{external_table}

**Status:** `{external_status['genuine_reference_status']}`. No genuine
compatible external policy was executed. No source-engine trace or matched
PhysX evaluation was available.

> Cross-engine adapter infrastructure is implemented and verified using
> synthetic fixtures. Genuine compatible external-policy transfer and
> quantitative PhysX-to-MuJoCo degradation measurement remain unvalidated.

See [`{docs_link}`]({docs_link}) for the full
audit.

## 10. Statistical limitations

- Eight-trial empirical acceptance is exploratory. With a 10% threshold, any
  observed physical fall fails the empirical batch criterion.
- Pointwise Wilson intervals are not simultaneous confidence statements over
  the full severity search, all axes, or all policies.
- Finite severity screening cannot prove the absence of unobserved failure
  pockets.
- Censored bounds do not identify exact physical robustness limits.
- Repeated deterministic scenarios do not establish a population fall
  probability.
- Calibration seeds 101/202/303 are not independent RL-training replicates.
- Current factor differences are descriptive; no causal DR-attribution or
  statistical-significance claim is supported.
- Equal axis weighting is a reporting convention, not a physical law.
- The calibrated family has weak nominal forward-velocity tracking.
- No causal training-time randomization effect has been established.

## 11. Reproducibility and computational cost

| Item | Value |
| --- | --- |
| Run ID | `{manifest['run_id']}` |
| Manifest digest | `{manifest['manifest_digest']}` |
| Scientific config digest | `{manifest['scientific_identity']['config_sha256']}` |
| Master seed | {config.master_seed} |
| Policy artifacts | {manifest['scientific_identity']['policies']['policy_count']} validated native ONNX policies |
| Contract SHA-256 | `{manifest['scientific_identity']['contract_sha256']}` |
| Model fingerprint | `{manifest['scientific_identity']['model_fingerprint']}` |
| Episode cache hits (last simulator execution) | {summary['cache']['hits']} |
| Episode cache misses (last simulator execution) | {summary['cache']['misses']} |
| Simulator episodes executed (last simulator execution) | {summary['cache']['simulator_episodes_executed']} |
| Total simulator episodes in run | {summary['cache']['total_simulator_episodes_in_run']} |
| Simulator episodes this invocation | {summary['execution']['simulator_episodes_executed_this_invocation']} |
| Last invocation was cache replay | {_fmt(bool(summary['execution'].get('replay_invocation', False)))} |
| Measured runtime (last simulator execution) | {_fmt(summary['execution']['runtime_sec'], 3)} s |
| Budget limited | {summary['execution']['budget_limited']} |
| Python | {manifest['scientific_identity']['environment']['python_version']} |
| NumPy / SciPy | {manifest['scientific_identity']['environment']['dependency_versions'].get('numpy')} / {manifest['scientific_identity']['environment']['dependency_versions'].get('scipy')} |
| MuJoCo / ONNX Runtime | {manifest['scientific_identity']['environment']['dependency_versions'].get('mujoco')} / {manifest['scientific_identity']['environment']['dependency_versions'].get('onnxruntime')} |

The runtime above is **measured** for the last execution invocation (or the
original run when the report is regenerated without simulation). It is not a
promise for the larger statistical profile. The frozen scenario ledgers are in
`../ledgers/`; the machine-readable manifest is
`../manifests/run_manifest.json`; generated artifact hashes are in
`../manifests/artifact_hashes.json`.

### Policy artifact hashes

{policy_hash_table}

### Frozen seed-ledger digests

{ledger_table}

All native artifacts listed above are `fast_calibrated` controllers with
`is_reinforcement_learning_policy = false`. No synthetic fixture is included in
this table.

Reproduction commands:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 run g1_sim2sim g1_run_benchmark plan --profile {config.profile_id}
ros2 run g1_sim2sim g1_run_benchmark run --profile {config.profile_id} \\
  --cache-dir {config.cache_dir} --output-dir {config.output_dir}
ros2 run g1_sim2sim g1_run_benchmark status --run-dir <run_dir>
ros2 run g1_sim2sim g1_run_benchmark verify --run-dir <run_dir>
ros2 run g1_sim2sim g1_run_benchmark report --run-dir <run_dir>
```

Resume:

```bash
ros2 run g1_sim2sim g1_run_benchmark run --profile {config.profile_id} \\
  --cache-dir {config.cache_dir} --output-dir {config.output_dir} --resume
```

Report-only regeneration performs no simulator episodes.

## 12. Conclusions and future work

### Software infrastructure accomplishments

The deterministic lockstep benchmark, seven-axis disturbance suite, seed
ledger, statistical evaluator, content-addressed cache, radius solver, Task 10
resumable orchestrator, aggregation/sensitivity reporting, figures, external
adapter, ROS 2 integration, and regression suite are implemented and verified.

### Observed calibrated-controller performance

{nominal_conclusion} {sensitivity_conclusion} Survival robustness and velocity
tracking are distinct endpoints; neither establishes accurate locomotion.

### Remaining scientific objectives

1. Introduce a validated, source-compatible G1 morphology for genuine external
   policies.
2. Acquire or train genuine RL locomotion policies.
3. Verify nominal velocity tracking before robustness attribution.
4. Train a controlled full-DR and LOO family with consistent budgets and
   independent training seeds.
5. Perform matched source-engine and target-engine evaluations.
6. Execute the larger statistical protocol with independent confirmation.

These objectives are **not** completed by this report. The original causal
training-time domain-randomization question and genuine cross-engine scientific
validation remain open.
"""
    return report
