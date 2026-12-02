"""Task 10 ablation orchestration, aggregation, reporting, and CLI tests."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts" / "policies"
GOLDEN = REPO_ROOT / "artifacts" / "golden_traces"

try:
    from g1_sim2sim.benchmark.ablation_cli import main as ablation_cli_main
    from g1_sim2sim.benchmark.ablation_config import (
        AblationRunConfig,
        ExecutionBudget,
        load_ablation_profile,
    )
    from g1_sim2sim.benchmark.ablation_orchestrator import (
        run_full_ablation_benchmark,
    )
    from g1_sim2sim.benchmark.aggregation import (
        aggregate_variant_axis_rows,
        build_radius_matrix_rows,
        nominal_performance_rows,
        severity_response_rows,
    )
    from g1_sim2sim.benchmark.bisection import BisectionResult, ProbedPoint
    from g1_sim2sim.benchmark.checkpoint import (
        CellRecord,
        CheckpointError,
        load_or_create_checkpoint,
        planned_cells,
    )
    from g1_sim2sim.benchmark.config import SearchConfig
except ModuleNotFoundError:
    sys.path.insert(0, str(REPO_ROOT / "src" / "g1_sim2sim"))
    from g1_sim2sim.benchmark.ablation_cli import main as ablation_cli_main
    from g1_sim2sim.benchmark.ablation_config import (
        AblationRunConfig,
        ExecutionBudget,
        load_ablation_profile,
    )
    from g1_sim2sim.benchmark.ablation_orchestrator import (
        run_full_ablation_benchmark,
    )
    from g1_sim2sim.benchmark.aggregation import (
        aggregate_variant_axis_rows,
        build_radius_matrix_rows,
        nominal_performance_rows,
        severity_response_rows,
    )
    from g1_sim2sim.benchmark.bisection import BisectionResult, ProbedPoint
    from g1_sim2sim.benchmark.checkpoint import (
        CellRecord,
        CheckpointError,
        load_or_create_checkpoint,
        planned_cells,
    )
    from g1_sim2sim.benchmark.config import SearchConfig

from g1_sim2sim.benchmark.aggregation import summarize_batch_episodes
from g1_sim2sim.benchmark.policy_discovery import (
    PolicyArtifact,
    _ensure_unique_policies,
    discover_calibrated_family,
)
from g1_sim2sim.benchmark.plots import heatmap_values, plot_sensitivity
from g1_sim2sim.benchmark.report_generator import generate_report_bundle
from g1_sim2sim.benchmark.run_manifest import (
    build_run_manifest,
    load_run_manifest,
    verify_manifest,
)
from g1_sim2sim.benchmark.seed_ledger import SeedLedger
from g1_sim2sim.benchmark.sensitivity import (
    build_baseline_comparison_rows,
    build_factor_summaries,
    build_paired_sensitivity_rows,
    ranking_rows,
)
from g1_sim2sim.contract import load_contract
from g1_sim2sim.disturbances.config import CANONICAL_AXES, load_disturbance_config
from g1_sim2sim.sim.mujoco_env import _default_scene_path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifact_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for root in (ARTIFACTS, GOLDEN):
        for path in sorted(root.glob("*")):
            if path.is_file():
                hashes[str(path)] = _sha256(path)
    return hashes


def _quick_config(**overrides) -> AblationRunConfig:
    config = load_ablation_profile("quick")
    updates = {
        "n_trials": 1,
        "duration_sec": 0.2,
        "search": SearchConfig(
            screening_points=2,
            tol=0.5,
            max_iterations=0,
            max_evaluations=2,
        ),
        "cache_dir": "unused-cache",
        "output_dir": "unused-results",
    }
    updates.update(overrides)
    return config.with_overrides(**updates)


def _record(
    config: AblationRunConfig,
    variant: str,
    seed: int,
    axis: str,
    *,
    normalized_radius: float | None,
    status: str = "monotonic_converged",
    censored: bool = False,
    non_monotonic: bool = False,
    point_summaries: bool = True,
) -> CellRecord:
    result = _bisection_result(
        config,
        variant,
        seed,
        axis,
        normalized_radius=normalized_radius,
        status=status,
        censored=censored,
        non_monotonic=non_monotonic,
        point_summaries=point_summaries,
    )
    record = CellRecord(
        run_id="synthetic-run",
        manifest_digest="0" * 64,
        cell_id=f"{variant}_seed{seed}__{axis}",
        variant_name=variant,
        policy_seed=int(seed),
        axis_name=axis,
        policy_id=f"{variant}_seed{seed}",
        policy_sha256=hashlib.sha256(f"{variant}:{seed}".encode()).hexdigest(),
        state="completed",
        result=result,
        point_summaries=(
            _point_summaries(config, axis) if point_summaries else []
        ),
        nominal_summary=_nominal_summary(config, axis),
        implementation_fingerprint="f" * 64,
    )
    return record.finalize()


def _point_summaries(
    config: AblationRunConfig, axis: str
) -> list[dict]:
    bounds = _axis_bounds(axis)
    rows = []
    for normalized in (0.0, 0.5, 1.0):
        severity = bounds[0] + normalized * (bounds[1] - bounds[0])
        rows.append(
            {
                "requested_severity": severity,
                "effective_severity": severity,
                "axis_name": axis,
                "axis_unit": _axis_unit(axis),
                "n_requested": config.n_trials,
                "n_attempted": config.n_trials,
                "n_valid": config.n_trials,
                "n_completed": config.n_trials,
                "n_falls": 0,
                "n_invalid": 0,
                "n_missing": 0,
                "n_numerical_failures": 0,
                "n_inference_errors": 0,
                "n_simulation_errors": 0,
                "mean_commanded_vx": 0.3,
                "mean_vx": 0.01,
                "mean_vy": 0.0,
                "mean_wz": 0.0,
                "mean_torque_norm": 1.0,
                "mean_survival_time": config.duration_sec,
                "fall_rate": 0.0,
                "wilson_ci_low": 0.0,
                "wilson_ci_high": 0.4,
                "wilson_applicable": True,
                "tracking_status": "tracking_not_evaluated",
                "vx_rmse_mean": 0.3,
                "vy_rmse_mean": 0.01,
                "wz_rmse_mean": 0.02,
                "completed_vx_rmse_mean": 0.3,
                "completed_vy_rmse_mean": 0.01,
                "completed_wz_rmse_mean": 0.02,
                "effective_parameters": {"severity": severity},
                "push_event_count": 1 if axis == "push_impulse_mps" else 0,
                "batch_result_key": None,
                "cache_hits": 0,
                "cache_misses": 0,
                "simulator_episodes_executed": 0,
            }
        )
    return rows


def _nominal_summary(config: AblationRunConfig, axis: str) -> dict:
    summary = _point_summaries(config, axis)[0]
    summary["mean_commanded_vx"] = 0.3
    summary["mean_vx"] = 0.01
    summary["vx_rmse_mean"] = 0.29
    return summary


def _axis_bounds(axis: str) -> tuple[float, float]:
    spec = load_disturbance_config().axis(axis)
    return float(spec.severity_min), float(spec.severity_max)


def _axis_unit(axis: str) -> str:
    return load_disturbance_config().axis(axis).unit


def _normalized_to_raw(axis: str, normalized: float) -> float:
    low, high = _axis_bounds(axis)
    return low + float(normalized) * (high - low)


def _metrics(
    severity: float,
    *,
    falls: int = 0,
    n: int = 8,
    axis: str = "push_impulse_mps",
    wilson: bool = True,
) -> dict:
    fall_rate = falls / n
    return {
        "n_requested": n,
        "n_attempted": n,
        "n_valid": n,
        "n_completed": n - falls,
        "n_falls": falls,
        "n_numerical_failures": 0,
        "n_inference_errors": 0,
        "n_simulation_errors": 0,
        "n_invalid": 0,
        "n_missing": 0,
        "fall_rate": fall_rate,
        "survival_rate": 1.0 - fall_rate,
        "wilson_ci_low": 0.0 if wilson else None,
        "wilson_ci_high": 0.35 if wilson else None,
        "wilson_applicable": wilson,
        "mean_survival_time": 4.0 - falls * 1.0,
        "std_survival_time": 0.1,
        "median_survival_time": 4.0,
        "min_survival_time": 1.0 if falls else 4.0,
        "vx_rmse_mean": 0.3,
        "vx_rmse_std": 0.01,
        "vy_rmse_mean": 0.01,
        "vy_rmse_std": 0.0,
        "wz_rmse_mean": 0.02,
        "wz_rmse_std": 0.0,
        "valid_vx_rmse_mean": 0.3,
        "valid_vx_rmse_std": 0.01,
        "valid_vy_rmse_mean": 0.01,
        "valid_vy_rmse_std": 0.0,
        "valid_wz_rmse_mean": 0.02,
        "valid_wz_rmse_std": 0.0,
        "completed_vx_rmse_mean": 0.3,
        "completed_vx_rmse_std": 0.01,
        "completed_vy_rmse_mean": 0.01,
        "completed_vy_rmse_std": 0.0,
        "completed_wz_rmse_mean": 0.02,
        "completed_wz_rmse_std": 0.0,
        "mean_torque_norm": 1.0,
        "requested_severity": severity,
        "effective_severity": severity,
        "effective_parameters": {"severity": severity},
        "tracking_status": "tracking_not_evaluated",
        "tracking_qualified": None,
        "policy_id": "synthetic",
        "variant_name": "synthetic",
        "policy_seed": 101,
        "policy_sha256": "a" * 64,
        "policy_provenance": {"source": "fast_calibrated"},
        "statistical_interpretation": "sampled",
        "batch_complete": True,
        "batch_valid": True,
    }


def _bisection_result(
    config: AblationRunConfig,
    variant: str,
    seed: int,
    axis: str,
    *,
    normalized_radius: float | None,
    status: str,
    censored: bool = False,
    non_monotonic: bool = False,
    point_summaries: bool = True,
) -> dict:
    raw_radius = (
        None
        if normalized_radius is None
        else _normalized_to_raw(axis, normalized_radius)
    )
    points = []
    for index, normalized in enumerate((0.0, 0.5, 1.0)):
        severity = _normalized_to_raw(axis, normalized)
        falls = 0 if normalized <= (normalized_radius or 0.0) else max(
            1, int(config.n_trials)
        )
        decision_status = "pass" if falls == 0 else "fail"
        if status in ("indeterminate", "nominal_independent"):
            decision_status = "indeterminate"
        points.append(
            ProbedPoint(
                normalized_severity=normalized,
                requested_severity=severity,
                effective_severity=severity,
                decision={
                    "status": decision_status,
                    "accepted": None if decision_status == "indeterminate" else falls == 0,
                },
                metrics=_metrics(
                    severity,
                    falls=falls,
                    n=config.n_trials,
                    axis=axis,
                ),
                batch_result_key=None,
                cache_hits=1,
                cache_misses=0,
                simulator_episodes_executed=0,
                reused_effective_config=False,
                effective_key=f"{axis}-{index}",
            ).to_dict()
        )
    nominal_metrics = _metrics(
        0.0, falls=0, n=config.n_trials, axis=axis
    )
    return {
        "policy_id": f"{variant}_seed{seed}",
        "variant_name": variant,
        "policy_seed": int(seed),
        "policy_sha256": hashlib.sha256(f"{variant}:{seed}".encode()).hexdigest(),
        "policy_provenance": {
            "source": "fast_calibrated",
            "is_calibrated": True,
            "is_reinforcement_learning_policy": False,
        },
        "axis_name": axis,
        "axis_unit": _axis_unit(axis),
        "endpoint_type": "survival_only",
        "acceptance_mode": config.acceptance_mode,
        "max_fall_rate": config.max_fall_rate,
        "confidence": config.confidence,
        "n_trials": config.n_trials,
        "duration_sec": config.duration_sec,
        "scenario_profile": config.scenario_profile.name,
        "seed_ledger_sha256": "e" * 64,
        "status": status,
        "nominal_passed": status not in ("nominal_failed", "invalid_nominal_batch"),
        "nominal_tracking_status": "tracking_not_evaluated",
        "robustness_radius": raw_radius,
        "normalized_radius": normalized_radius,
        "last_passing_severity": raw_radius,
        "first_failing_severity": (
            None
            if censored or raw_radius is None
            else _normalized_to_raw(
                axis, min(1.0, float(normalized_radius) + 0.1)
            )
        ),
        "normalized_bracket_width": (
            None if raw_radius is None else 0.05
        ),
        "upper_bound_censored": bool(censored),
        "monotonicity_violated": bool(non_monotonic),
        "largest_tested_passing_severity": raw_radius,
        "metrics_at_radius": (
            None
            if raw_radius is None
            else _metrics(raw_radius, n=config.n_trials, axis=axis)
        ),
        "nominal_metrics": nominal_metrics,
        "probed_points": points,
        "n_unique_evaluations": len(points),
        "n_refinement_iterations": 0,
        "cache_keys": [],
        "cache_hits": len(points),
        "cache_misses": 0,
        "simulator_episodes_executed": 0,
        "wall_time_sec": 0.0,
        "termination_reason": status,
        "interpretation_notes": [],
        "cache_hit": False,
    }


def _synthetic_records(
    config: AblationRunConfig,
    radius_fn,
    *,
    missing: set[tuple[str, int, str]] | None = None,
    status_fn=None,
) -> dict[str, CellRecord]:
    missing = missing or set()
    records: dict[str, CellRecord] = {}
    for key in planned_cells(config):
        if (key.variant, key.policy_seed, key.axis) in missing:
            continue
        normalized = radius_fn(key)
        status, censored, non_monotonic = (
            status_fn(key) if status_fn is not None else ("monotonic_converged", False, False)
        )
        if status in (
            "nominal_failed",
            "nominal_tracking_failed",
            "nominal_indeterminate",
            "invalid_evaluation",
            "invalid_nominal_batch",
        ):
            normalized = None
        records[key.cell_id] = _record(
            config,
            key.variant,
            key.policy_seed,
            key.axis,
            normalized_radius=normalized,
            status=status,
            censored=censored,
            non_monotonic=non_monotonic,
        )
    return records


def _inventory_for(config: AblationRunConfig):
    return discover_calibrated_family(config.variants, config.policy_seeds)


def _manifest_for(
    config: AblationRunConfig,
    inventory,
    *,
    scene_path=None,
    output_dir=None,
    cache_dir=None,
):
    return build_run_manifest(
        config,
        inventory,
        load_contract(),
        load_disturbance_config(),
        scene_path or _default_scene_path(),
        output_dir=output_dir,
        cache_dir=cache_dir,
    )


# ---------------------------------------------------------------------------
# Test 1: discovery and complete matrix planning
# ---------------------------------------------------------------------------
def test_01_policy_discovery_and_matrix_planning(tmp_path: Path) -> None:
    full = load_ablation_profile("full_exploratory")
    inventory = discover_calibrated_family(full.variants, full.policy_seeds)
    assert len(inventory.artifacts) == 21
    assert set(inventory.variants) == set(full.variants)
    assert inventory.policy_seeds == (101, 202, 303)
    assert full.planned_cell_count == 147
    assert full.aggregated_cell_count == 49
    assert full.paired_comparison_count == 105
    assert full.screening_episode_workload == 21 * 7 * 5 * 8
    assert full.maximum_episode_workload == 21 * 7 * 9 * 8
    assert inventory.groups["synthetic_fixture"]["status"] == "excluded_by_default"
    assert inventory.groups["external_reference"]["status"] == (
        "blocked_no_compatible_artifact"
    )
    assert inventory.external_reference_status == "blocked_no_compatible_artifact"
    assert all(not item.to_manifest_payload()["is_synthetic"] for item in inventory.artifacts)

    quick = load_ablation_profile("quick")
    quick_inventory = discover_calibrated_family(
        quick.variants, quick.policy_seeds
    )
    assert len(quick_inventory.artifacts) == 3
    assert quick.planned_cell_count == 6
    assert quick.aggregated_cell_count == 6
    assert quick.paired_comparison_count == 10

    with pytest.raises(FileNotFoundError):
        discover_calibrated_family(full.variants, full.policy_seeds, artifacts_dir=tmp_path)

    duplicate = replace(inventory.artifacts[0], policy_id=inventory.artifacts[1].policy_id)
    with pytest.raises(ValueError, match="duplicate policy identifiers"):
        _ensure_unique_policies([duplicate, inventory.artifacts[1]])
    with pytest.raises(ValueError):
        quick.with_overrides(policy_seeds=(101, 101))
    with pytest.raises(ValueError):
        quick.with_overrides(variants=("not_a_variant",))
    with pytest.raises(ValueError):
        quick.with_overrides(axes=(CANONICAL_AXES[0], CANONICAL_AXES[0]))
    with pytest.raises(ValueError, match="include-external-reference"):
        discover_calibrated_family(
            quick.variants,
            quick.policy_seeds,
            include_external_reference=True,
        )


# ---------------------------------------------------------------------------
# Test 2: manifest identity and deterministic ordering
# ---------------------------------------------------------------------------
def test_02_manifest_identity_and_execution_order(tmp_path: Path) -> None:
    quick = _quick_config()
    inventory = _inventory_for(quick)
    first = _manifest_for(
        quick, inventory, output_dir=tmp_path / "a", cache_dir=tmp_path / "c1"
    )
    second = _manifest_for(
        quick, inventory, output_dir=tmp_path / "b", cache_dir=tmp_path / "c2"
    )
    assert first["manifest_digest"] == second["manifest_digest"]
    assert first["run_id"] == second["run_id"]
    verify_manifest(first)

    changed_seed = quick.with_overrides(master_seed=quick.master_seed + 1)
    changed = _manifest_for(changed_seed, inventory)
    assert changed["manifest_digest"] != first["manifest_digest"]

    changed_axes = quick.with_overrides(axes=("friction_scale",))
    changed_axes_inventory = _inventory_for(changed_axes)
    changed_axes_manifest = _manifest_for(changed_axes, changed_axes_inventory)
    assert changed_axes_manifest["manifest_digest"] != first["manifest_digest"]

    changed_policy_inventory = replace(
        inventory,
        artifacts=(
            replace(inventory.artifacts[0], onnx_sha256="1" * 64),
            *inventory.artifacts[1:],
        ),
    )
    changed_policy_manifest = _manifest_for(quick, changed_policy_inventory)
    assert changed_policy_manifest["manifest_digest"] != first["manifest_digest"]

    scene = tmp_path / "scene.xml"
    robot = tmp_path / "g1_23dof.xml"
    source_scene = _default_scene_path()
    robot.write_text(
        (source_scene.parent / "g1_23dof.xml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    scene.write_text(
        source_scene.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    scene_before = _manifest_for(quick, inventory, scene_path=scene)
    scene.write_text(
        scene.read_text(encoding="utf-8") + "\n<!-- changed model -->\n",
        encoding="utf-8",
    )
    scene_after = _manifest_for(quick, inventory, scene_path=scene)
    assert scene_before["manifest_digest"] != scene_after["manifest_digest"]

    order_a = tuple(key.cell_id for key in planned_cells(quick))
    order_b = tuple(key.cell_id for key in planned_cells(quick))
    assert order_a == order_b
    assert order_a[0].startswith("baseline_none_seed101__")
    assert order_a[-1].startswith("loo_no_push_seed101__")

    protocol = quick.evaluation_protocol("push_impulse_mps")
    protocol_other = quick.evaluation_protocol("friction_scale")
    axis_push = load_disturbance_config().axis("push_impulse_mps")
    axis_friction = load_disturbance_config().axis("friction_scale")
    ledger_push = SeedLedger.from_protocol(protocol, axis_push, severity=0.0)
    ledger_friction = SeedLedger.from_protocol(
        protocol_other, axis_friction, severity=0.0
    )
    assert [trial.cmd_vel for trial in ledger_push] == [
        trial.cmd_vel for trial in ledger_friction
    ]
    assert [trial.command_seed for trial in ledger_push] == [
        trial.command_seed for trial in ledger_friction
    ]

    run_dir = tmp_path / "run"
    checkpoint = load_or_create_checkpoint(
        run_dir,
        run_id=first["run_id"],
        manifest_digest=first["manifest_digest"],
        planned=planned_cells(quick),
        resume=False,
    )
    checkpoint.save(run_dir)
    with pytest.raises(CheckpointError):
        load_or_create_checkpoint(
            run_dir,
            run_id=first["run_id"],
            manifest_digest=changed["manifest_digest"],
            planned=planned_cells(quick),
            resume=True,
        )


# ---------------------------------------------------------------------------
# Test 3: checkpoint, interruption, resume, and budgets
# ---------------------------------------------------------------------------
def _fake_search(sim, runner, axis_spec, protocol, **kwargs):
    evaluate_batch = kwargs["evaluate_batch"]
    evaluate_batch(axis_spec.severity_min)
    return BisectionResult(
        policy_id="synthetic",
        variant_name="synthetic",
        policy_seed=101,
        policy_sha256="a" * 64,
        policy_provenance={"source": "fast_calibrated"},
        axis_name=axis_spec.name,
        axis_unit=axis_spec.unit,
        endpoint_type="survival_only",
        acceptance_mode=protocol.acceptance_mode,
        max_fall_rate=protocol.max_fall_rate,
        confidence=protocol.confidence,
        n_trials=protocol.n_trials,
        duration_sec=protocol.duration_sec,
        scenario_profile=protocol.scenario_profile.name,
        seed_ledger_sha256="e" * 64,
        status="monotonic_converged",
        nominal_passed=True,
        nominal_tracking_status="tracking_not_evaluated",
        robustness_radius=axis_spec.severity_min,
        normalized_radius=0.0,
        last_passing_severity=axis_spec.severity_min,
        first_failing_severity=axis_spec.severity_max,
        normalized_bracket_width=1.0,
        upper_bound_censored=False,
        monotonicity_violated=False,
        largest_tested_passing_severity=axis_spec.severity_min,
        metrics_at_radius=_metrics(axis_spec.severity_min, n=protocol.n_trials),
        nominal_metrics=_metrics(axis_spec.severity_min, n=protocol.n_trials),
        probed_points=[],
        n_unique_evaluations=1,
        n_refinement_iterations=0,
        cache_keys=[],
        cache_hits=0,
        cache_misses=0,
        simulator_episodes_executed=0,
        wall_time_sec=0.0,
        termination_reason="tolerance",
        interpretation_notes=[],
    )


def _tiny_config(cache_dir: Path, output_dir: Path, **overrides):
    config = _quick_config(
        variants=("full_dr", "baseline_none", "loo_no_push"),
        policy_seeds=(101,),
        axes=("friction_scale",),
        cache_dir=str(cache_dir),
        output_dir=str(output_dir),
    )
    updates = dict(overrides)
    return config.with_overrides(**updates)


def test_03_checkpoint_resume_budget_and_corruption(tmp_path: Path) -> None:
    config = _tiny_config(tmp_path / "cache", tmp_path / "out")
    inventory = _inventory_for(config)
    budget = ExecutionBudget(max_cells=1)
    first = run_full_ablation_benchmark(
        config,
        inventory,
        output_dir=config.output_dir,
        execution_budget=budget,
        search_fn=_fake_search,
        generate_reports=False,
    )
    assert first.completed_policy_axis_cells == 1
    assert first.missing_policy_axis_cells == 2
    assert first.budget_limited is True
    assert Path(first.run_dir, "checkpoint.json").is_file()
    assert not list(Path(first.run_dir).rglob("*.tmp"))

    resumed = run_full_ablation_benchmark(
        config,
        inventory,
        output_dir=config.output_dir,
        execution_budget=ExecutionBudget(max_cells=2),
        search_fn=_fake_search,
        generate_reports=False,
    )
    assert resumed.run_id == first.run_id
    assert resumed.completed_policy_axis_cells == 3
    assert resumed.missing_policy_axis_cells == 0
    assert resumed.run_complete is True
    assert resumed.simulator_episodes_executed_this_invocation == 2

    # Corrupt a completed record: resume must reject it, not silently rerun.
    run_dir = Path(first.run_dir)
    cell = sorted((run_dir / "cells").glob("*.json"))[0]
    payload = json.loads(cell.read_text(encoding="utf-8"))
    payload["cell"]["result"]["status"] = "tampered"
    cell.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointError):
        run_full_ablation_benchmark(
            config,
            inventory,
            output_dir=config.output_dir,
            execution_budget=ExecutionBudget(max_cells=1),
            search_fn=_fake_search,
            generate_reports=False,
        )

    # A changed scientific identity cannot resume the old checkpoint.
    changed = config.with_overrides(master_seed=config.master_seed + 1)
    changed_inventory = _inventory_for(changed)
    with pytest.raises(CheckpointError):
        run_full_ablation_benchmark(
            changed,
            changed_inventory,
            output_dir=config.output_dir,
            run_dir=run_dir,
            execution_budget=ExecutionBudget(max_cells=1),
            search_fn=_fake_search,
            generate_reports=False,
        )


def test_03b_episode_budget_preserves_partial_cell(tmp_path: Path) -> None:
    config = _tiny_config(
        tmp_path / "cache",
        tmp_path / "out",
        variants=("full_dr",),
        axes=("friction_scale",),
    )
    inventory = _inventory_for(config)
    summary = run_full_ablation_benchmark(
        config,
        inventory,
        output_dir=config.output_dir,
        execution_budget=ExecutionBudget(max_new_episodes=1),
        search_fn=_fake_search,
        generate_reports=False,
    )
    assert summary.completed_policy_axis_cells == 0
    assert summary.missing_policy_axis_cells == 1
    assert summary.budget_limited is True
    assert summary.budget_stop_reason == "max_new_episodes"
    assert summary.simulator_episodes_executed_this_invocation == 1
    assert list(Path(summary.run_dir, "cells").glob("*.partial.json"))


# ---------------------------------------------------------------------------
# Test 4: aggregation and missing-value semantics
# ---------------------------------------------------------------------------
def test_04_aggregation_statuses_and_missing_values(tmp_path: Path) -> None:
    config = load_ablation_profile("full_exploratory")
    disturbance = load_disturbance_config()
    statuses = [
        ("monotonic_converged", False, False),
        ("upper_bound_censored", True, False),
        ("non_monotonic", False, True),
        ("quantized", False, False),
        ("budget_exhausted", False, False),
        ("indeterminate", False, False),
        ("nominal_failed", False, False),
        ("invalid_evaluation", False, False),
    ]

    def radius_fn(key):
        if key.axis == "friction_scale":
            return 1.0
        return (key.policy_seed % 7) / 10.0

    def status_fn(key):
        index = (key.policy_seed + config.axes.index(key.axis)) % len(statuses)
        return statuses[index]

    missing_key = ("loo_no_push", 303, "solver_dt_scale")
    records = _synthetic_records(
        config,
        radius_fn,
        missing={missing_key},
        status_fn=status_fn,
    )
    matrix = build_radius_matrix_rows(
        config, _inventory_for(config), records, disturbance
    )
    assert len(matrix) == 147
    missing_row = next(
        row
        for row in matrix
        if row["cell_id"] == "loo_no_push_seed303__solver_dt_scale"
    )
    assert missing_row["cell_state"] == "not_evaluated"
    assert missing_row["normalized_operational_radius"] is None
    assert missing_row["status_category"] == "not_evaluated"
    for row in matrix:
        value = row["normalized_operational_radius"]
        if value is not None:
            assert 0.0 <= value <= 1.0
    undefined = [
        row
        for row in matrix
        if row["radius_status"] in ("nominal_failed", "invalid_evaluation")
    ]
    assert undefined
    assert all(row["normalized_operational_radius"] is None for row in undefined)
    censored = [row for row in matrix if row["upper_bound_censored"]]
    assert censored
    assert all(row["normalized_operational_radius"] is not None for row in censored)

    aggregated = aggregate_variant_axis_rows(config, matrix)
    assert len(aggregated) == 49
    assert all(row["wilson_interval_aggregation"] == "not_performed" for row in aggregated)
    friction = next(
        row
        for row in aggregated
        if row["variant"] == "full_dr" and row["disturbance_axis"] == "friction_scale"
    )
    assert friction["defined_radius_seeds"] == 2
    assert friction["seed_coverage"] == pytest.approx(2 / 3)
    assert friction["mean_normalized_radius"] == pytest.approx(1.0)
    assert friction["descriptive_std_normalized_radius"] == pytest.approx(0.0)
    missing_aggregate = next(
        row
        for row in aggregated
        if row["variant"] == "loo_no_push"
        and row["disturbance_axis"] == "solver_dt_scale"
    )
    assert missing_aggregate["defined_radius_seeds"] < 3
    assert missing_aggregate["seed_coverage"] < 1.0
    assert missing_aggregate["mean_normalized_radius"] is not None

    severity = severity_response_rows(records, config)
    assert severity
    assert all(row["axis_name"] in CANONICAL_AXES for row in severity)
    nominal = nominal_performance_rows(
        config, records, _inventory_for(config)
    )
    assert len(nominal) == 21
    assert all(row["tracking_status"] == "tracking_not_evaluated" for row in nominal)


# ---------------------------------------------------------------------------
# Test 5: matched-seed paired sensitivity
# ---------------------------------------------------------------------------
def _sensitivity_records(config, seed_values):
    def radius_fn(key):
        if key.variant == "full_dr":
            return seed_values[key.policy_seed]["full"]
        if key.variant == "baseline_none":
            return seed_values[key.policy_seed]["baseline"]
        if key.variant == "loo_no_push" and key.axis == "push_impulse_mps":
            return seed_values[key.policy_seed]["loo_push"]
        if key.variant == "loo_no_friction" and key.axis == "friction_scale":
            return seed_values[key.policy_seed]["loo_friction"]
        return seed_values[key.policy_seed]["full"]

    return _synthetic_records(config, radius_fn)


def test_05_matched_seed_paired_sensitivity() -> None:
    config = load_ablation_profile("full_exploratory").with_overrides(
        policy_seeds=(101,)
    )
    records = _sensitivity_records(
        config,
        {101: {"full": 0.5, "baseline": 0.4, "loo_push": 0.25, "loo_friction": 0.75}},
    )
    matrix = build_radius_matrix_rows(
        config, _inventory_for(config), records, load_disturbance_config()
    )
    paired = build_paired_sensitivity_rows(config, matrix)
    assert len(paired) == 5 * 7
    push_push = next(
        row
        for row in paired
        if row["factor"] == "external_push" and row["axis_name"] == "push_impulse_mps"
    )
    assert push_push["delta_radius_full_minus_loo"] == pytest.approx(0.25)
    assert push_push["retention_percent_loo_over_full"] == pytest.approx(50.0)
    friction = next(
        row
        for row in paired
        if row["factor"] == "ground_friction" and row["axis_name"] == "friction_scale"
    )
    assert friction["delta_radius_full_minus_loo"] == pytest.approx(-0.25)
    assert friction["retention_percent_loo_over_full"] == pytest.approx(150.0)
    tie = next(
        row
        for row in paired
        if row["factor"] == "observation_noise" and row["axis_name"] == "push_impulse_mps"
    )
    assert tie["delta_radius_full_minus_loo"] == pytest.approx(0.0)

    summaries = build_factor_summaries(config, paired)
    push_summary = next(row for row in summaries if row["factor"] == "external_push")
    assert push_summary["on_axis_mean"] == pytest.approx(0.25)
    assert push_summary["cross_axis_mean_complete"] is not None
    assert push_summary["cross_axis_complete"]["axis_coverage"] == 7
    ranking = ranking_rows(config, summaries)
    assert len(ranking) == 5
    push_rank = next(row for row in ranking if row["factor"] == "external_push")
    assert push_rank["cross_axis_rank"] is not None
    assert push_rank["descriptive_rank"] is not None
    assert "not causal" in push_rank["content_label"]

    # Zero full-DR denominator must not divide by zero.
    zero_records = _sensitivity_records(
        config,
        {101: {"full": 0.0, "baseline": 0.0, "loo_push": 0.2, "loo_friction": 0.2}},
    )
    zero_matrix = build_radius_matrix_rows(
        config, _inventory_for(config), zero_records, load_disturbance_config()
    )
    zero_paired = build_paired_sensitivity_rows(config, zero_matrix)
    zero_push = next(
        row
        for row in zero_paired
        if row["factor"] == "external_push" and row["axis_name"] == "push_impulse_mps"
    )
    assert zero_push["retention_percent_loo_over_full"] is None

    # Incomplete axis coverage: quick profile has only two axes.
    quick = load_ablation_profile("quick").with_overrides(policy_seeds=(101,))
    quick_records = _sensitivity_records(
        quick,
        {101: {"full": 0.5, "baseline": 0.4, "loo_push": 0.25, "loo_friction": 0.75}},
    )
    quick_matrix = build_radius_matrix_rows(
        quick, _inventory_for(quick), quick_records, load_disturbance_config()
    )
    quick_paired = build_paired_sensitivity_rows(quick, quick_matrix)
    quick_summaries = build_factor_summaries(quick, quick_paired)
    push_quick = next(
        row for row in quick_summaries if row["factor"] == "external_push"
    )
    assert push_quick["cross_axis_mean_complete"] is None
    assert push_quick["cross_axis_partial"]["axis_coverage"] == 2

    baseline_rows = build_baseline_comparison_rows(config, matrix)
    assert len(baseline_rows) == 7
    assert any(row["delta_full_minus_baseline"] == pytest.approx(0.1) for row in baseline_rows)


# ---------------------------------------------------------------------------
# Test 6: ranking, ties, censoring, unresolved comparisons
# ---------------------------------------------------------------------------
def test_06_ranking_ties_censoring_and_unresolved() -> None:
    config = load_ablation_profile("full_exploratory").with_overrides(
        policy_seeds=(101, 202)
    )

    def radius_fn(key):
        if key.variant == "full_dr":
            return 0.5
        if key.variant == "loo_no_push":
            return 0.7 if key.axis == "push_impulse_mps" else 0.5
        if key.variant == "loo_no_friction":
            return 0.45 if key.axis == "friction_scale" else 0.5
        if key.variant == "loo_no_mass_com":
            return 0.45 if key.axis == "payload_mass_kg" else 0.5
        if key.variant == "loo_no_actuator_pd":
            return 0.45 if key.axis == "pd_kp_kd_drop" else 0.5
        return 0.5

    def status_fn(key):
        if key.variant == "loo_no_push":
            return ("upper_bound_censored", True, False)
        return ("monotonic_converged", False, False)

    records = _synthetic_records(config, radius_fn, status_fn=status_fn)
    matrix = build_radius_matrix_rows(
        config, _inventory_for(config), records, load_disturbance_config()
    )
    paired = build_paired_sensitivity_rows(config, matrix)
    summaries = build_factor_summaries(config, paired)
    ranking = ranking_rows(config, summaries)
    assert len(ranking) == 5
    assert all(row["descriptive_rank"] is not None for row in ranking)
    ranks = [row["descriptive_rank"] for row in ranking]
    assert ranks == sorted(ranks)
    push = next(row for row in ranking if row["factor"] == "external_push")
    friction = next(row for row in ranking if row["factor"] == "ground_friction")
    assert push["mean_on_axis_paired_difference"] < 0
    assert push["negative_difference_count"] > 0
    assert friction["mean_on_axis_paired_difference"] > 0
    assert push["censored_pair_count"] > 0
    assert any(
        row["interpretation_status"] == "resolution_limited_tie"
        for row in ranking
    )
    for row in ranking:
        assert (
            "causal" in row["key_takeaway"]
            or "operational" in row["key_takeaway"]
            or "not resolved" in row["key_takeaway"]
            or "unavailable" in row["key_takeaway"]
        )
        assert row["content_label"].startswith("paired calibrated-controller")

    # Incomplete data: leave one complete candidate with no defined cross score.
    partial_config = config.with_overrides(axes=CANONICAL_AXES[:6])
    partial_records = _synthetic_records(partial_config, lambda key: 0.5)
    partial_matrix = build_radius_matrix_rows(
        partial_config,
        _inventory_for(partial_config),
        partial_records,
        load_disturbance_config(),
    )
    partial_paired = build_paired_sensitivity_rows(partial_config, partial_matrix)
    partial_ranking = ranking_rows(
        partial_config, build_factor_summaries(partial_config, partial_paired)
    )
    assert all(row["descriptive_rank"] is None for row in partial_ranking)
    assert all(
        row["interpretation_status"] == "unrankable_cross_axis_incomplete"
        for row in partial_ranking
    )


# ---------------------------------------------------------------------------
# Test 7: real MuJoCo end-to-end orchestration
# ---------------------------------------------------------------------------
def test_07_real_mujoco_end_to_end(tmp_path: Path) -> None:
    before = _artifact_hashes()
    config = load_ablation_profile("quick").with_overrides(
        variants=("full_dr", "baseline_none"),
        policy_seeds=(101,),
        axes=("push_impulse_mps", "friction_scale"),
        n_trials=1,
        duration_sec=4.0,
        search=SearchConfig(
            screening_points=3,
            tol=0.5,
            max_iterations=0,
            max_evaluations=3,
        ),
        cache_dir=str(tmp_path / "cache"),
        output_dir=str(tmp_path / "results"),
    )
    inventory = _inventory_for(config)
    summary = run_full_ablation_benchmark(
        config,
        inventory,
        output_dir=config.output_dir,
        generate_reports=False,
    )
    assert summary.run_complete is True
    assert summary.completed_policy_axis_cells == 4
    assert summary.missing_policy_axis_cells == 0
    assert summary.simulator_episodes_executed_this_invocation > 0
    run_dir = Path(summary.run_dir)
    records = {}
    for cell_file in sorted((run_dir / "cells").glob("*.json")):
        payload = json.loads(cell_file.read_text(encoding="utf-8"))
        records[payload["cell"]["cell_id"]] = payload["cell"]
    assert len(records) == 4
    assert any(
        record["result"]["status"] in ("monotonic_converged", "upper_bound_censored")
        for record in records.values()
    )
    for record in records.values():
        assert record["result"]["n_trials"] == 1
        assert record["result"]["duration_sec"] == 4.0
        assert record["nominal_summary"] is not None
    push_events = [
        summary_row["push_event_count"]
        for record in records.values()
        if record["axis_name"] == "push_impulse_mps"
        for summary_row in record["point_summaries"]
        if summary_row["requested_severity"] > 0.0
    ]
    assert any(int(value or 0) >= 1 for value in push_events)

    # Zero-severity nominal behavior is identical across axes for one policy.
    full_friction = records["full_dr_seed101__friction_scale"]["nominal_summary"]
    full_push = records["full_dr_seed101__push_impulse_mps"]["nominal_summary"]
    assert full_friction["vx_rmse_mean"] == pytest.approx(
        full_push["vx_rmse_mean"], abs=1e-12
    )
    assert full_friction["mean_vx"] == pytest.approx(
        full_push["mean_vx"], abs=1e-12
    )
    assert _artifact_hashes() == before


# ---------------------------------------------------------------------------
# Test 8: structured outputs and report generation
# ---------------------------------------------------------------------------
def _write_bundle(
    config, records, inventory, root: Path, *, allow_incomplete: bool = False
):
    manifest = _manifest_for(config, inventory, output_dir=root)
    return generate_report_bundle(
        config,
        manifest,
        records,
        table_dir=root / "tables",
        figure_dir=root / "figures",
        report_dir=root / "reports",
        manifest_dir=root / "manifests",
        ledger_dir=root / "ledgers",
        allow_incomplete=allow_incomplete,
        inventory=inventory,
        disturbance_config=load_disturbance_config(),
        execution_summary={
            "runtime_sec": 1.0,
            "cache_hits": 3,
            "cache_misses": 1,
            "simulator_episodes_executed": 1,
        },
        verification_metadata={
            "regression_test_count": 91,
            "regression_runtime_sec": 60.0,
            "golden_trace_parity": {
                "teacher_obs_max_abs_error": 0.0,
                "teacher_action_max_abs_error": 1.2e-6,
                "closed_loop_max_abs_error": 2.1e-6,
                "atol": 1e-5,
            },
        },
    )


def test_08_structured_outputs_and_report(tmp_path: Path) -> None:
    config = load_ablation_profile("quick")
    inventory = _inventory_for(config)
    records = _synthetic_records(
        config,
        lambda key: 1.0 if key.axis == "friction_scale" else 0.4,
        status_fn=lambda key: (
            ("upper_bound_censored", True, False)
            if key.axis == "friction_scale"
            else ("monotonic_converged", False, False)
        ),
    )
    result = _write_bundle(config, records, inventory, tmp_path / "complete")
    table_dir = tmp_path / "complete" / "tables"
    for name in (
        "robustness_radius_matrix.csv",
        "robustness_radius_aggregated.csv",
        "paired_sensitivity.csv",
        "dr_ablation_ranking.csv",
        "severity_response.csv",
        "nominal_performance.csv",
        "external_reference_status.csv",
        "run_summary.json",
    ):
        assert (table_dir / name).is_file(), name
    assert len(list(csv.DictReader((table_dir / "robustness_radius_matrix.csv").open()))) == 6
    assert len(list(csv.DictReader((table_dir / "robustness_radius_aggregated.csv").open()))) == 6
    assert len(list(csv.DictReader((table_dir / "paired_sensitivity.csv").open()))) == 10
    assert len(list(csv.DictReader((table_dir / "dr_ablation_ranking.csv").open()))) == 5
    external_rows = list(
        csv.DictReader((table_dir / "external_reference_status.csv").open())
    )
    assert len(external_rows) == 7
    assert all(row["evaluation_available"] == "false" for row in external_rows)
    assert all(row["synthetic_fixture"] == "false" for row in external_rows)
    assert all(row["supported_axes"] == "" for row in external_rows)
    summary = json.loads((table_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["run_completeness"] == "complete"
    assert summary["partial_report"] is False
    assert summary["reference_policy_status"]["genuine_reference_status"] == (
        "blocked_no_compatible_artifact"
    )
    assert summary["external_reference_status"]["synthetic_fixtures_included"] is False

    report = (tmp_path / "complete" / "reports" / "ABLATION_REPORT.md").read_text(
        encoding="utf-8"
    )
    assert "## 11. Reproducibility and computational cost" in report
    assert "## 10. Statistical limitations" in report
    assert "calibrated" in report
    assert "not causal" in report or "not causal training-factor" in report
    assert "Regression suite: **91**" in report
    for link in ("../tables/robustness_radius_matrix.csv", "../figures/fig1_loo_heatmap.png"):
        assert link in report
        target = (tmp_path / "complete" / "reports" / link).resolve()
        assert target.is_file()
    manifest = load_run_manifest(
        tmp_path / "complete" / "manifests" / "run_manifest.json"
    )
    verify_manifest(manifest)
    artifact_hashes = json.loads(
        (tmp_path / "complete" / "manifests" / "artifact_hashes.json").read_text(
            encoding="utf-8"
        )
    )
    assert artifact_hashes["artifact_count"] > 10

    # Partial report: missing cells must be explicit, never zero-filled.
    partial_records = dict(records)
    partial_records.pop("full_dr_seed101__push_impulse_mps")
    partial_records.pop("loo_no_push_seed101__friction_scale")
    partial = _write_bundle(
        config,
        partial_records,
        inventory,
        tmp_path / "partial",
        allow_incomplete=True,
    )
    partial_report = (
        tmp_path / "partial" / "reports" / "ABLATION_REPORT.md"
    ).read_text(encoding="utf-8")
    assert "PARTIAL RUN" in partial_report
    partial_summary = json.loads(
        (tmp_path / "partial" / "tables" / "run_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert partial_summary["run_completeness"] == "incomplete"
    assert partial_summary["missing_policy_axis_cells"] == 2
    partial_matrix = list(
        csv.DictReader(
            (tmp_path / "partial" / "tables" / "robustness_radius_matrix.csv").open()
        )
    )
    missing_rows = [
        row for row in partial_matrix if row["cell_state"] == "not_evaluated"
    ]
    assert len(missing_rows) == 2
    assert all(row["normalized_operational_radius"] == "" for row in missing_rows)

    with pytest.raises(ValueError, match="incomplete"):
        _write_bundle(
            config, partial_records, inventory, tmp_path / "nope", allow_incomplete=False
        )


# ---------------------------------------------------------------------------
# Test 9: plot correctness and provenance
# ---------------------------------------------------------------------------
def test_09_figures_and_data_provenance(tmp_path: Path) -> None:
    config = load_ablation_profile("full_exploratory").with_overrides(
        policy_seeds=(101,),
        reporting=load_ablation_profile(
            "full_exploratory"
        ).reporting.model_copy(update={"svg": True, "dpi": 200}),
    )
    inventory = _inventory_for(config)

    def radius_fn(key):
        base = 0.7
        if key.variant == "full_dr":
            base = 0.6
        if key.variant == "loo_no_push" and key.axis == "push_impulse_mps":
            base = 0.8
        if key.axis in ("friction_scale", "actuator_delay_ms", "solver_dt_scale"):
            return 1.0
        if key.axis == "obs_noise_scale":
            return 0.4
        return base

    def status_fn(key):
        if key.axis in ("friction_scale", "actuator_delay_ms", "solver_dt_scale"):
            return ("upper_bound_censored", True, False)
        if key.variant == "loo_no_mass_com" and key.axis == "payload_mass_kg":
            return ("non_monotonic", False, True)
        return ("monotonic_converged", False, False)

    records = _synthetic_records(config, radius_fn, status_fn=status_fn)
    result = _write_bundle(config, records, inventory, tmp_path / "figures")
    figure_dir = tmp_path / "figures" / "figures"
    for name in (
        "fig1_loo_heatmap.png",
        "fig2_dr_marginal_ranking.png",
        "fig3_survival_curves_with_wilson_ci.png",
        "fig4_nominal_tracking.png",
        "fig5_observation_noise_tracking.png",
        "fig6_radius_status_coverage.png",
    ):
        path = figure_dir / name
        assert path.is_file() and path.stat().st_size > 0
        image = __import__("matplotlib.image", fromlist=["imread"]).imread(path)
        assert image.shape[0] > 100 and image.shape[1] > 100
        assert np.asarray(image).std() > 0.0

    matrix = build_radius_matrix_rows(
        config, inventory, records, load_disturbance_config()
    )
    aggregated = aggregate_variant_axis_rows(config, matrix)
    values, censored, available = heatmap_values(config, aggregated)
    assert values.shape == (7, 7)
    assert available[config.variants.index("full_dr"), config.axes.index("push_impulse_mps")]
    assert 0.0 <= values[config.variants.index("full_dr"), config.axes.index("push_impulse_mps")] <= 1.0
    assert censored[config.variants.index("full_dr"), config.axes.index("friction_scale")]
    assert not censored[config.variants.index("full_dr"), config.axes.index("push_impulse_mps")]
    assert available.sum() == 49

    paired = build_paired_sensitivity_rows(config, matrix)
    ranking = ranking_rows(config, build_factor_summaries(config, paired))
    push = next(row for row in ranking if row["factor"] == "external_push")
    assert push["mean_on_axis_paired_difference"] < 0.0
    svg_path = figure_dir / "fig2_dr_marginal_ranking.svg"
    assert svg_path.is_file()
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "Normalized paired operational-score difference" in svg_text
    assert "descriptive standard deviations" in svg_text
    fig5_svg = (figure_dir / "fig5_observation_noise_tracking.svg").read_text(
        encoding="utf-8"
    )
    assert "Yaw-rate RMSE (rad/s)" in fig5_svg
    assert "Observed fall rate" in fig5_svg
    assert "unitree" not in fig5_svg.lower()
    fig3_svg = (figure_dir / "fig3_survival_curves_with_wilson_ci.svg").read_text(
        encoding="utf-8"
    )
    assert "Requested physical severity" in fig3_svg
    fig4_svg = (figure_dir / "fig4_nominal_tracking.svg").read_text(
        encoding="utf-8"
    )
    assert "Mean achieved forward velocity (m/s)" in fig4_svg
    assert result["summary"]["figures_traceable_to_tables"] is True


# ---------------------------------------------------------------------------
# Test 10: cache replay and final CLI verification
# ---------------------------------------------------------------------------
def test_10_cache_replay_and_cli(tmp_path: Path) -> None:
    before = _artifact_hashes()
    cache = tmp_path / "cache"
    output = tmp_path / "results"
    base_args = [
        "--profile",
        "quick",
        "--variants",
        "full_dr",
        "--policy-seeds",
        "101",
        "--axes",
        "friction_scale",
        "--n-trials",
        "1",
        "--duration",
        "0.2",
        "--screening-points",
        "2",
        "--tol",
        "0.5",
        "--max-iter",
        "0",
        "--max-evaluations",
        "2",
        "--cache-dir",
        str(cache),
        "--output-dir",
        str(output),
    ]
    assert ablation_cli_main(["plan", *base_args]) == 0
    assert not cache.exists()

    assert ablation_cli_main(["run", *base_args]) == 0
    run_dirs = sorted((output / "runs").iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    manifest = load_run_manifest(run_dir / "run_manifest.json")
    verify_manifest(manifest)
    summary = json.loads(
        (output / "tables" / "run_summary.json").read_text(encoding="utf-8")
    )
    cold_episodes = summary["cache"]["simulator_episodes_executed"]
    assert cold_episodes > 0
    scientific_names = (
        "robustness_radius_matrix.csv",
        "robustness_radius_aggregated.csv",
        "paired_sensitivity.csv",
        "dr_ablation_ranking.csv",
        "severity_response.csv",
        "nominal_performance.csv",
        "external_reference_status.csv",
        "full_dr_vs_baseline.csv",
    )
    cold_bytes = {
        name: (output / "tables" / name).read_bytes() for name in scientific_names
    }
    cold_severity_rows = list(
        csv.DictReader((output / "tables" / "severity_response.csv").open())
    )

    assert ablation_cli_main(["run", *base_args]) == 0
    warm_summary = json.loads(
        (output / "tables" / "run_summary.json").read_text(encoding="utf-8")
    )
    assert warm_summary["execution"]["simulator_episodes_executed_this_invocation"] == 0
    assert warm_summary["run_id"] == summary["run_id"]
    assert warm_summary["run_completeness"] == summary["run_completeness"]
    for name in scientific_names:
        assert (output / "tables" / name).read_bytes() == cold_bytes[name], name
    warm_severity_rows = list(
        csv.DictReader((output / "tables" / "severity_response.csv").open())
    )
    assert warm_severity_rows == cold_severity_rows

    status_code = ablation_cli_main(
        ["status", "--profile", "quick", "--run-dir", str(run_dir)]
    )
    assert status_code == 0
    verify_code = ablation_cli_main(
        ["verify", "--profile", "quick", "--run-dir", str(run_dir)]
    )
    assert verify_code == 0
    report_code = ablation_cli_main(
        [
            "report",
            "--profile",
            "quick",
            "--run-dir",
            str(run_dir),
            "--allow-incomplete-report",
        ]
    )
    assert report_code == 0
    assert _artifact_hashes() == before


def test_10b_search_cache_recovery_after_run_directory_loss(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    output = tmp_path / "results"
    args = [
        "--profile",
        "quick",
        "--variants",
        "full_dr",
        "--policy-seeds",
        "101",
        "--axes",
        "push_impulse_mps",
        "--n-trials",
        "1",
        "--duration",
        "0.2",
        "--screening-points",
        "2",
        "--tol",
        "0.5",
        "--max-iter",
        "0",
        "--max-evaluations",
        "2",
        "--cache-dir",
        str(cache),
        "--output-dir",
        str(output),
    ]
    assert ablation_cli_main(["run", *args]) == 0
    run_dir = sorted((output / "runs").iterdir())[0]
    cold_rows = list(
        csv.DictReader((output / "tables" / "severity_response.csv").open())
    )
    assert cold_rows
    import shutil

    shutil.rmtree(run_dir)
    assert ablation_cli_main(["run", *args]) == 0
    warm_summary = json.loads(
        (output / "tables" / "run_summary.json").read_text(encoding="utf-8")
    )
    assert warm_summary["execution"]["simulator_episodes_executed_this_invocation"] == 0
    warm_rows = list(
        csv.DictReader((output / "tables" / "severity_response.csv").open())
    )
    assert warm_rows == cold_rows
    assert len(warm_rows) == len(cold_rows)
