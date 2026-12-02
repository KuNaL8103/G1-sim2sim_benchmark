"""Paired calibrated-controller sensitivity, ranking, and baseline contrasts.

These are descriptive matched-seed operational-score differences between
calibrated configurations. They are not causal estimates of removing a
training-time domain randomization.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..disturbances.config import CANONICAL_AXES
from .ablation_config import AblationRunConfig

FULL_VARIANT = "full_dr"
BASELINE_VARIANT = "baseline_none"
BASELINE_FACTOR = "full_dr_vs_baseline_none"


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _median(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if values else None


def _std(values: Sequence[float]) -> float | None:
    return float(np.std(values, ddof=0)) if values else None


def _row_key(row: dict[str, Any]) -> tuple[str, int, str]:
    return (
        str(row["variant"]),
        int(row["policy_seed"]),
        str(row["disturbance_axis"]),
    )


def _radius(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def build_paired_sensitivity_rows(
    config: AblationRunConfig,
    matrix_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    indexed = {_row_key(row): row for row in matrix_rows}
    rows: list[dict[str, Any]] = []
    for factor in config.factors:
        for seed in config.policy_seeds:
            for axis in config.axes:
                full = indexed.get((FULL_VARIANT, int(seed), axis))
                loo = indexed.get((factor.loo_variant, int(seed), axis))
                full_radius = (
                    None
                    if full is None
                    else _radius(full["normalized_operational_radius"])
                )
                loo_radius = (
                    None
                    if loo is None
                    else _radius(loo["normalized_operational_radius"])
                )
                if full is None:
                    comparison_status = "missing_full_dr_cell"
                elif loo is None:
                    comparison_status = "missing_loo_cell"
                elif full_radius is None and loo_radius is None:
                    comparison_status = "undefined_both_radii"
                elif full_radius is None:
                    comparison_status = "undefined_full_dr_radius"
                elif loo_radius is None:
                    comparison_status = "undefined_loo_radius"
                else:
                    comparison_status = "computed"
                delta = (
                    full_radius - loo_radius
                    if full_radius is not None and loo_radius is not None
                    else None
                )
                full_censored = bool(
                    False if full is None else full["upper_bound_censored"]
                )
                loo_censored = bool(
                    False if loo is None else loo["upper_bound_censored"]
                )
                full_nonmono = bool(
                    False if full is None else full["monotonicity_violated"]
                )
                loo_nonmono = bool(
                    False if loo is None else loo["monotonicity_violated"]
                )
                retention = None
                if (
                    delta is not None
                    and full_radius is not None
                    and full_radius > 0.0
                    and loo_radius is not None
                ):
                    retention = 100.0 * loo_radius / full_radius
                rows.append(
                    {
                        "run_id": config.profile_id,
                        "factor": factor.factor,
                        "loo_variant": factor.loo_variant,
                        "primary_matched_axis": factor.primary_axis,
                        "axis_name": axis,
                        "is_primary_axis": axis == factor.primary_axis,
                        "policy_seed": int(seed),
                        "full_dr_status": (
                            "not_evaluated" if full is None else full["radius_status"]
                        ),
                        "loo_status": (
                            "not_evaluated" if loo is None else loo["radius_status"]
                        ),
                        "full_dr_normalized_radius": full_radius,
                        "loo_normalized_radius": loo_radius,
                        "delta_radius_full_minus_loo": delta,
                        "retention_percent_loo_over_full": retention,
                        "comparison_status": comparison_status,
                        "full_dr_censored": full_censored,
                        "loo_censored": loo_censored,
                        "either_censored": full_censored or loo_censored,
                        "full_dr_non_monotonic": full_nonmono,
                        "loo_non_monotonic": loo_nonmono,
                        "search_resolution": float(config.search.tol),
                        "full_dr_raw_radius": (
                            None
                            if full is None
                            else full["raw_operational_radius"]
                        ),
                        "loo_raw_radius": (
                            None if loo is None else loo["raw_operational_radius"]
                        ),
                        "axis_unit": (
                            (full or loo or {}).get("axis_unit", "")
                        ),
                        "seed_ledger_sha256": (
                            (full or loo or {}).get("seed_ledger_sha256")
                        ),
                    }
                )
    return rows


def _summary_block(
    values: Sequence[float],
    *,
    expected: int,
    censored: int,
    non_monotonic: int,
) -> dict[str, Any]:
    return {
        "n_valid_pairs": len(values),
        "n_expected_pairs": int(expected),
        "mean": _mean(values),
        "median": _median(values),
        "std_descriptive": _std(values),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "censored_pairs": int(censored),
        "non_monotonic_pairs": int(non_monotonic),
        "coverage_complete": len(values) == expected and expected > 0,
    }


def _rank_rows(
    rows: list[dict[str, Any]],
    value_key: str,
    rank_key: str,
    basis: str,
    resolution: float,
) -> None:
    candidates = [row for row in rows if row.get(value_key) is not None]
    candidates.sort(
        key=lambda row: (
            -float(row[value_key]),
            str(row["factor"]),
        )
    )
    group_number = 0
    previous: float | None = None
    group_members: list[dict[str, Any]] = []
    for row in candidates:
        value = float(row[value_key])
        if previous is None or abs(previous - value) > resolution:
            group_number += 1
            group_members = []
            previous = value
        row[rank_key] = group_number
        row[f"{rank_key}_basis"] = basis
        row[f"{rank_key}_tie_within_resolution"] = True
        group_members.append(row)
    for row in rows:
        if row.get(rank_key) is None:
            row[f"{rank_key}_basis"] = "unavailable"
            row[f"{rank_key}_tie_within_resolution"] = None
    for group in {
        int(row[rank_key])
        for row in candidates
        if row.get(rank_key) is not None
    }:
        members = [
            row for row in candidates if int(row[rank_key]) == group
        ]
        for row in members:
            row[f"{rank_key}_group_size"] = len(members)
            row[f"{rank_key}_tie_within_resolution"] = len(members) > 1


def build_factor_summaries(
    config: AblationRunConfig,
    paired_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    required_axes = set(CANONICAL_AXES)
    for factor in config.factors:
        rows = [row for row in paired_rows if row["factor"] == factor.factor]
        on_axis = [
            row
            for row in rows
            if row["axis_name"] == factor.primary_axis
            and row["delta_radius_full_minus_loo"] is not None
        ]
        on_axis_values = [
            float(row["delta_radius_full_minus_loo"]) for row in on_axis
        ]
        on_axis_summary = _summary_block(
            on_axis_values,
            expected=len(config.policy_seeds),
            censored=sum(1 for row in on_axis if row["either_censored"]),
            non_monotonic=sum(
                1
                for row in on_axis
                if row["full_dr_non_monotonic"] or row["loo_non_monotonic"]
            ),
        )

        complete_seed_deltas: list[float] = []
        complete_seed_censored = 0
        complete_seed_nonmono = 0
        for seed in config.policy_seeds:
            seed_rows = [
                row for row in rows if int(row["policy_seed"]) == int(seed)
            ]
            by_axis = {str(row["axis_name"]): row for row in seed_rows}
            if not required_axes.issubset(set(by_axis)):
                continue
            seed_values = [
                by_axis[axis]["delta_radius_full_minus_loo"]
                for axis in CANONICAL_AXES
            ]
            if any(value is None for value in seed_values):
                continue
            complete_seed_deltas.append(
                float(np.mean([float(value) for value in seed_values]))
            )
            complete_seed_censored += sum(
                1 for axis in CANONICAL_AXES if by_axis[axis]["either_censored"]
            )
            complete_seed_nonmono += sum(
                1
                for axis in CANONICAL_AXES
                if by_axis[axis]["full_dr_non_monotonic"]
                or by_axis[axis]["loo_non_monotonic"]
            )
        cross_complete = _summary_block(
            complete_seed_deltas,
            expected=len(config.policy_seeds),
            censored=complete_seed_censored,
            non_monotonic=complete_seed_nonmono,
        )
        cross_complete["required_axes"] = list(CANONICAL_AXES)
        cross_complete["axis_coverage"] = (
            len(CANONICAL_AXES)
            if cross_complete["coverage_complete"]
            else 0
        )

        partial_values = [
            float(row["delta_radius_full_minus_loo"])
            for row in rows
            if row["delta_radius_full_minus_loo"] is not None
        ]
        partial = _summary_block(
            partial_values,
            expected=len(config.factors) * 0
            + len(config.policy_seeds) * len(config.axes),
            censored=sum(1 for row in rows if row["either_censored"]),
            non_monotonic=sum(
                1
                for row in rows
                if row["full_dr_non_monotonic"] or row["loo_non_monotonic"]
            ),
        )
        contributing_axes = sorted(
            {
                str(row["axis_name"])
                for row in rows
                if row["delta_radius_full_minus_loo"] is not None
            }
        )
        partial["contributing_axes"] = contributing_axes
        partial["axis_coverage"] = len(contributing_axes)

        summaries.append(
            {
                "factor": factor.factor,
                "loo_variant": factor.loo_variant,
                "primary_axis": factor.primary_axis,
                "on_axis": on_axis_summary,
                "cross_axis_complete": cross_complete,
                "cross_axis_partial": partial,
                "valid_pair_count": int(
                    sum(
                        1
                        for row in rows
                        if row["delta_radius_full_minus_loo"] is not None
                    )
                ),
                "expected_pair_count": len(config.policy_seeds)
                * len(config.axes),
                "censored_pair_count": sum(
                    1 for row in rows if row["either_censored"]
                ),
                "negative_difference_count": sum(
                    1
                    for row in rows
                    if row["delta_radius_full_minus_loo"] is not None
                    and float(row["delta_radius_full_minus_loo"]) < 0.0
                ),
                "zero_difference_count": sum(
                    1
                    for row in rows
                    if row["delta_radius_full_minus_loo"] is not None
                    and float(row["delta_radius_full_minus_loo"]) == 0.0
                ),
                "positive_difference_count": sum(
                    1
                    for row in rows
                    if row["delta_radius_full_minus_loo"] is not None
                    and float(row["delta_radius_full_minus_loo"]) > 0.0
                ),
                "on_axis_mean": on_axis_summary["mean"],
                "cross_axis_mean_complete": cross_complete["mean"],
                "cross_axis_mean_partial": partial["mean"],
                "resolution": float(config.search.tol),
            }
        )

    _rank_rows(
        summaries,
        "cross_axis_mean_complete",
        "cross_axis_rank",
        "complete_seven_axis_matched_seed",
        float(config.search.tol),
    )
    _rank_rows(
        summaries,
        "on_axis_mean",
        "on_axis_rank",
        "primary_matched_axis",
        float(config.search.tol),
    )
    for row in summaries:
        if row["cross_axis_mean_complete"] is not None:
            row["descriptive_rank"] = row["cross_axis_rank"]
            row["ranking_basis"] = "complete_seven_axis"
            row["interpretation_status"] = (
                "resolution_limited_tie"
                if row.get("cross_axis_rank_tie_within_resolution")
                else "descriptive_operational_ordering"
            )
        elif row["on_axis_mean"] is not None:
            row["descriptive_rank"] = None
            row["ranking_basis"] = "on_axis_only"
            row["interpretation_status"] = "unrankable_cross_axis_incomplete"
        else:
            row["descriptive_rank"] = None
            row["ranking_basis"] = "unavailable"
            row["interpretation_status"] = "unrankable_undefined_radius"
    return summaries


def ranking_rows(
    config: AblationRunConfig,
    factor_summaries: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary in factor_summaries:
        on_axis = summary["on_axis"]
        cross = summary["cross_axis_complete"]
        cross_mean = cross["mean"]
        if cross_mean is None:
            takeaway = (
                "Complete seven-axis paired operational-score coverage is "
                "unavailable; no cross-axis descriptive rank is assigned."
            )
        elif summary.get("cross_axis_rank_tie_within_resolution"):
            takeaway = (
                "Tied within the declared search-resolution threshold; the "
                "ordering is not resolved by this experiment."
            )
        else:
            direction = (
                "larger"
                if float(cross_mean) > 0.0
                else ("smaller" if float(cross_mean) < 0.0 else "equal")
            )
            takeaway = (
                f"The full-DR-labelled configuration has a descriptively "
                f"{direction} mean paired operational score across the seven "
                "axes. This is not a causal training-factor effect."
            )
        rows.append(
            {
                "factor": summary["factor"],
                "loo_variant": summary["loo_variant"],
                "primary_matched_axis": summary["primary_axis"],
                "mean_on_axis_paired_difference": on_axis["mean"],
                "median_on_axis_paired_difference": on_axis["median"],
                "std_on_axis_descriptive": on_axis["std_descriptive"],
                "mean_cross_axis_paired_difference": cross_mean,
                "median_cross_axis_paired_difference": cross["median"],
                "std_cross_axis_descriptive": cross["std_descriptive"],
                "valid_on_axis_pairs": on_axis["n_valid_pairs"],
                "expected_on_axis_pairs": on_axis["n_expected_pairs"],
                "valid_cross_axis_seed_scores": cross["n_valid_pairs"],
                "expected_cross_axis_seed_scores": cross["n_expected_pairs"],
                "axis_coverage": cross["axis_coverage"],
                "censored_pair_count": int(summary["censored_pair_count"]),
                "on_axis_rank": summary.get("on_axis_rank"),
                "cross_axis_rank": summary.get("cross_axis_rank"),
                "descriptive_rank": summary.get("descriptive_rank"),
                "ranking_basis": summary.get("ranking_basis"),
                "interpretation_status": summary.get("interpretation_status"),
                "negative_difference_count": int(
                    summary["negative_difference_count"]
                ),
                "zero_difference_count": int(summary["zero_difference_count"]),
                "positive_difference_count": int(
                    summary["positive_difference_count"]
                ),
                "resolution": float(config.search.tol),
                "content_label": (
                    "paired calibrated-controller configuration sensitivity; "
                    "not causal DR attribution"
                ),
                "key_takeaway": takeaway,
            }
        )
    return rows


def build_baseline_comparison_rows(
    config: AblationRunConfig,
    matrix_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    indexed = {_row_key(row): row for row in matrix_rows}
    rows: list[dict[str, Any]] = []
    for seed in config.policy_seeds:
        for axis in config.axes:
            full = indexed.get((FULL_VARIANT, int(seed), axis))
            baseline = indexed.get((BASELINE_VARIANT, int(seed), axis))
            full_radius = (
                None
                if full is None
                else _radius(full["normalized_operational_radius"])
            )
            baseline_radius = (
                None
                if baseline is None
                else _radius(baseline["normalized_operational_radius"])
            )
            rows.append(
                {
                    "axis_name": axis,
                    "policy_seed": int(seed),
                    "full_dr_normalized_radius": full_radius,
                    "baseline_none_normalized_radius": baseline_radius,
                    "delta_full_minus_baseline": (
                        full_radius - baseline_radius
                        if full_radius is not None and baseline_radius is not None
                        else None
                    ),
                    "comparison_status": (
                        "computed"
                        if full_radius is not None and baseline_radius is not None
                        else "undefined_or_missing"
                    ),
                    "either_censored": bool(
                        (False if full is None else full["upper_bound_censored"])
                        or (
                            False
                            if baseline is None
                            else baseline["upper_bound_censored"]
                        )
                    ),
                }
            )
    return rows


def baseline_summary(
    config: AblationRunConfig,
    baseline_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    values = [
        float(row["delta_full_minus_baseline"])
        for row in baseline_rows
        if row["delta_full_minus_baseline"] is not None
    ]
    complete_seed_values: list[float] = []
    for seed in config.policy_seeds:
        seed_rows = [
            row for row in baseline_rows if int(row["policy_seed"]) == int(seed)
        ]
        by_axis = {str(row["axis_name"]): row for row in seed_rows}
        if set(CANONICAL_AXES).issubset(set(by_axis)) and all(
            by_axis[axis]["delta_full_minus_baseline"] is not None
            for axis in CANONICAL_AXES
        ):
            complete_seed_values.append(
                float(
                    np.mean(
                        [
                            float(by_axis[axis]["delta_full_minus_baseline"])
                            for axis in CANONICAL_AXES
                        ]
                    )
                )
            )
    return {
        "comparison": BASELINE_FACTOR,
        "content_label": "descriptive full_dr vs baseline_none comparison",
        "mean_paired_difference": _mean(values),
        "median_paired_difference": _median(values),
        "std_descriptive": _std(values),
        "n_valid_pairs": len(values),
        "n_expected_pairs": len(config.policy_seeds) * len(config.axes),
        "mean_complete_seven_axis_score": _mean(complete_seed_values),
        "n_complete_seed_scores": len(complete_seed_values),
        "n_expected_seed_scores": len(config.policy_seeds),
        "censored_pairs": sum(
            1 for row in baseline_rows if row["either_censored"]
        ),
        "note": (
            "This is not one of the five LOO factor contrasts and does not "
            "assert that full_dr must outperform baseline_none."
        ),
    }
