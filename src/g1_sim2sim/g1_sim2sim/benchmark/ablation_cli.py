"""Task 10 orchestration CLI: plan/run/status/report/verify.

Exit codes:
0   complete run / successful non-simulation command
2   invalid arguments, configuration, or mandatory policy artifacts
3   corrupt/incompatible required artifacts or unrecoverable infrastructure error
4   valid but incomplete run (budget-limited or not all cells evaluated)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from ..disturbances.config import load_disturbance_config
from ..contract import load_contract
from ..sim.mujoco_env import _default_scene_path
from .ablation_config import (
    AblationRunConfig,
    ExecutionBudget,
    ablation_profile_names,
    load_ablation_profile,
)
from .ablation_orchestrator import publish_bundle, run_full_ablation_benchmark
from .checkpoint import (
    CheckpointError,
    load_cell_record,
    planned_cells,
)
from .config import CommandBounds, ScenarioProfile, canonical_sha256
from .policy_discovery import (
    discover_calibrated_family,
    external_reference_status_rows,
)
from .report_generator import generate_report_bundle
from .run_manifest import (
    build_run_manifest,
    load_run_manifest,
    verify_manifest,
)
from .seed_ledger import SeedLedger


def _comma_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--profile",
        choices=ablation_profile_names(),
        default="full_exploratory",
    )
    parser.add_argument("--config", default="", help="ablation YAML path")
    parser.add_argument("--variants", default="", help="comma-separated variants")
    parser.add_argument(
        "--policy-seeds", default="", help="comma-separated calibration seeds"
    )
    parser.add_argument("--axes", default="", help="comma-separated axes")
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--master-seed", type=int, default=None)
    parser.add_argument(
        "--scenario-profile",
        choices=["fixed_forward", "sampled_forward", "sampled_multi_axis"],
        default=None,
    )
    parser.add_argument("--max-fall-rate", type=float, default=None)
    parser.add_argument(
        "--acceptance-mode",
        choices=["empirical", "wilson_upper"],
        default=None,
    )
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument("--screening-points", type=int, default=None)
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--max-evaluations", type=int, default=None)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-new-episodes", type=int, default=None)
    parser.add_argument("--max-cells", type=int, default=None)
    parser.add_argument("--max-wall-time-sec", type=float, default=None)
    parser.add_argument(
        "--include-external-reference",
        action="store_true",
        help="opt in to a compatible external reference (currently unavailable)",
    )
    parser.add_argument("--allow-incomplete-report", action="store_true")
    parser.add_argument("--verification-json", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Task 10 calibrated-family ablation orchestrator. Quantitative "
            "evaluation uses deterministic lockstep; physical falls are valid."
        ),
        epilog=(
            "exit codes: 0 complete/success; 2 invalid input; 3 corrupt or "
            "unrecoverable infrastructure; 4 valid but incomplete matrix."
        ),
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, help_text in (
        ("plan", "validate profile and estimate workload without simulating"),
        ("run", "execute or resume the configured matrix"),
        ("status", "inspect an existing run/checkpoint"),
        ("report", "regenerate tables/figures/report from saved cells"),
        ("verify", "verify manifest, coverage, tables, and artifact hashes"),
    ):
        command = sub.add_parser(name, help=help_text)
        _add_common_arguments(command)
    return parser


def _scenario_override(
    current: ScenarioProfile, args: argparse.Namespace
) -> ScenarioProfile:
    name = args.scenario_profile
    if name is None or name == current.name:
        return current
    if name == "fixed_forward":
        return ScenarioProfile(
            name="fixed_forward",
            fixed_command=(0.3, 0.0, 0.0),
            initial_state_strategy="nominal",
            description="Fixed forward command override.",
        )
    if name == "sampled_forward":
        return ScenarioProfile(
            name="sampled_forward",
            command_bounds=CommandBounds(
                vx=(0.15, 0.45), vy=(0.0, 0.0), wz=(0.0, 0.0)
            ),
            initial_state_strategy="nominal",
        )
    return ScenarioProfile(
        name="sampled_multi_axis",
        command_bounds=CommandBounds(
            vx=(-0.2, 0.4), vy=(-0.1, 0.1), wz=(-0.3, 0.3)
        ),
        initial_state_strategy="nominal",
    )


def _apply_cli_overrides(
    config: AblationRunConfig, args: argparse.Namespace
) -> AblationRunConfig:
    updates: dict[str, Any] = {}
    if args.variants:
        updates["variants"] = tuple(_comma_list(args.variants))
    if args.policy_seeds:
        updates["policy_seeds"] = tuple(
            int(value) for value in _comma_list(args.policy_seeds)
        )
    if args.axes:
        updates["axes"] = tuple(_comma_list(args.axes))
    if args.n_trials is not None:
        updates["n_trials"] = int(args.n_trials)
    if args.duration is not None:
        updates["duration_sec"] = float(args.duration)
    if args.master_seed is not None:
        updates["master_seed"] = int(args.master_seed)
    if args.max_fall_rate is not None:
        updates["max_fall_rate"] = float(args.max_fall_rate)
    if args.acceptance_mode is not None:
        updates["acceptance_mode"] = args.acceptance_mode
    if args.confidence is not None:
        updates["confidence"] = float(args.confidence)
    if args.scenario_profile is not None:
        updates["scenario_profile"] = _scenario_override(
            config.scenario_profile, args
        )
    if args.cache_dir:
        updates["cache_dir"] = args.cache_dir
    if args.output_dir:
        updates["output_dir"] = args.output_dir
    if args.include_external_reference:
        updates["include_external_reference"] = True
    if args.allow_incomplete_report:
        updates["allow_incomplete_report"] = True
    if args.resume:
        updates["resume"] = True
    search_updates = config.search.model_dump(mode="python")
    if args.screening_points is not None:
        search_updates["screening_points"] = int(args.screening_points)
    if args.tol is not None:
        search_updates["tol"] = float(args.tol)
    if args.max_iter is not None:
        search_updates["max_iterations"] = int(args.max_iter)
    if args.max_evaluations is not None:
        search_updates["max_evaluations"] = int(args.max_evaluations)
    updates["search"] = search_updates
    budget_updates = config.execution_budget.model_dump(mode="python")
    if args.max_new_episodes is not None:
        budget_updates["max_new_episodes"] = int(args.max_new_episodes)
    if args.max_cells is not None:
        budget_updates["max_cells"] = int(args.max_cells)
    if args.max_wall_time_sec is not None:
        budget_updates["max_wall_time_sec"] = float(args.max_wall_time_sec)
    updates["execution_budget"] = budget_updates
    return config.with_overrides(**updates)


def _prepare(
    args: argparse.Namespace,
) -> tuple[AblationRunConfig, Any, Any, Any, dict[str, Any]]:
    config = _apply_cli_overrides(
        load_ablation_profile(args.profile, args.config or None), args
    )
    inventory = discover_calibrated_family(
        config.variants,
        config.policy_seeds,
        include_external_reference=config.include_external_reference,
    )
    contract = load_contract()
    disturbance = load_disturbance_config()
    manifest = build_run_manifest(
        config,
        inventory,
        contract,
        disturbance,
        _default_scene_path(),
        output_dir=config.output_dir,
        cache_dir=config.cache_dir,
    )
    return config, inventory, contract, disturbance, manifest


def _print_plan(
    config: AblationRunConfig,
    inventory: Any,
    manifest: dict[str, Any],
) -> None:
    print(f"Profile: {config.profile_id} — {config.label}")
    print(f"Scope: {config.scope}")
    print(f"Run ID: {manifest['run_id']}")
    print(f"Manifest digest: {manifest['manifest_digest']}")
    print(
        f"Policies: {len(inventory.artifacts)} validated native ONNX artifacts "
        f"({len(config.variants)} variants × {len(config.policy_seeds)} seeds)"
    )
    print(f"Variants: {', '.join(config.variants)}")
    print(f"Policy seeds: {', '.join(str(seed) for seed in config.policy_seeds)}")
    print(f"Axes ({len(config.axes)}): {', '.join(config.axes)}")
    print(
        f"Planned policy-axis cells: {config.planned_cell_count}; "
        f"aggregated variant-axis cells: {config.aggregated_cell_count}; "
        f"paired factor/seed/axis comparisons: {config.paired_comparison_count}"
    )
    print(
        f"Protocol: {config.n_trials} trials, {config.duration_sec:g} s, "
        f"{config.scenario_profile.name}, master seed {config.master_seed}, "
        f"{config.acceptance_mode} acceptance, max fall rate "
        f"{config.max_fall_rate:g}, confidence {config.confidence:g}"
    )
    print(
        f"Search: screening={config.search.screening_points}, tol="
        f"{config.search.tol:g}, max_iter={config.search.max_iterations}, "
        f"max_evaluations={config.search.max_evaluations}"
    )
    print(
        f"Episode workload: minimum screening {config.screening_episode_workload}; "
        f"configured maximum {config.maximum_episode_workload} "
        "(before cache reuse/early termination)"
    )
    rate = float(config.reporting.planning_episodes_per_second)
    print(
        f"Planning-time estimate: {config.screening_episode_workload / rate / 60.0:.1f}"
        f"–{config.maximum_episode_workload / rate / 60.0:.1f} min at the "
        f"documented {rate:g} episodes/s (machine-dependent, not a promise)."
    )
    print(
        f"Cache: {Path(config.cache_dir).resolve()} "
        f"({'exists' if Path(config.cache_dir).is_dir() else 'new'}); "
        "sequential writer required"
    )
    print(
        "Tracking qualification: "
        + (
            "not evaluated (no thresholds configured)"
            if config.tracking_thresholds is None
            else "configured"
        )
    )
    print(
        "Reference policy: "
        f"{inventory.external_reference_status}; synthetic fixtures excluded"
    )
    print(
        "Scientific interpretation: calibrated-controller sensitivity only; "
        "no causal DR attribution, and censored results are not exact limits."
    )
    if config.scope == "partial_integration_run":
        print(
            "WARNING: quick profile is a partial integration run, not the "
            "complete seven-variant ablation."
        )


def _config_from_stored_manifest(
    manifest: dict[str, Any], args: argparse.Namespace
) -> AblationRunConfig:
    scientific = dict(manifest["scientific_identity"]["config"])
    profile_id = str(scientific["profile_id"])
    base = load_ablation_profile(profile_id, args.config or None)
    payload = base.model_dump(mode="python")
    for key in (
        "schema_version",
        "scope",
        "variants",
        "policy_seeds",
        "axes",
        "preset",
        "n_trials",
        "duration_sec",
        "scenario_profile",
        "master_seed",
        "acceptance_mode",
        "max_fall_rate",
        "confidence",
        "tracking_thresholds",
        "search",
        "include_external_reference",
        "independent_confirmation_master_seed",
        "factors",
    ):
        if key in scientific:
            payload[key] = scientific[key]
    execution = manifest.get("execution_metadata") or {}
    if args.cache_dir:
        payload["cache_dir"] = args.cache_dir
    elif execution.get("cache_dir"):
        payload["cache_dir"] = execution["cache_dir"]
    if args.output_dir:
        payload["output_dir"] = args.output_dir
    elif execution.get("output_dir"):
        payload["output_dir"] = execution["output_dir"]
    return AblationRunConfig.model_validate(payload)


def _resolve_run_dir(
    args: argparse.Namespace,
    config: AblationRunConfig,
    manifest: dict[str, Any],
) -> Path:
    if args.run_dir:
        return Path(args.run_dir).expanduser()
    return Path(config.output_dir).expanduser() / "runs" / manifest["run_id"]


def _load_run_state(
    run_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = load_run_manifest(run_dir / "run_manifest.json")
    checkpoint_payload = json.loads(
        (run_dir / "checkpoint.json").read_text(encoding="utf-8")
    )
    if not isinstance(checkpoint_payload, dict):
        raise CheckpointError("checkpoint.json is not a JSON object")
    return manifest, checkpoint_payload


def _cell_records(
    run_dir: Path,
    checkpoint_payload: dict[str, Any],
    manifest: dict[str, Any],
):
    records = {}
    for cell_id in checkpoint_payload.get("completed", {}):
        records[cell_id] = load_cell_record(
            run_dir,
            cell_id,
            run_id=manifest["run_id"],
            manifest_digest=manifest["manifest_digest"],
        )
    return records


def _load_verification_metadata(
    args: argparse.Namespace, output_dir: Path
) -> dict[str, Any] | None:
    if args.verification_json is not None:
        payload = json.loads(
            Path(args.verification_json).read_text(encoding="utf-8")
        )
        return payload if isinstance(payload, dict) else None
    for candidate in (
        output_dir / "verification_metadata.json",
        output_dir.parent / "verification_metadata.json",
    ):
        if candidate.is_file():
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else None
    return None


def _run_command(
    config: AblationRunConfig, inventory: Any, args: argparse.Namespace
) -> int:
    started = time.perf_counter()

    def progress(event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "cell_start":
            print(
                f"[{event['completed']}/{event['planned']}] starting "
                f"{event['variant']} seed {event['policy_seed']} "
                f"axis {event['axis']}"
            )
        elif kind == "cell_complete":
            print(
                f"  completed {event['cell_id']}: status={event['status']} "
                f"radius={event['radius']} norm={event['normalized_radius']} "
                f"new_episodes={event['new_episodes']} "
                f"cache_hits={event['cache_hits']} "
                f"elapsed={event['elapsed_sec']:.1f}s"
            )
        elif kind == "budget_stop":
            print(f"  budget stop: {event['reason']}")
        elif kind == "cell_failed":
            print(f"  cell failed: {event['cell_id']}: {event['error']}")
        elif kind == "skip_completed":
            print(
                f"[{event['completed']}/{event['planned']}] already complete: "
                f"{event['cell_id']}"
            )

    summary = run_full_ablation_benchmark(
        config,
        inventory,
        output_dir=config.output_dir,
        run_dir=args.run_dir or None,
        resume=config.resume if config.resume else None,
        execution_budget=config.execution_budget,
        progress_callback=progress,
        verification_metadata=_load_verification_metadata(
            args, Path(config.output_dir)
        ),
    )
    elapsed = time.perf_counter() - started
    print()
    print(f"Run ID: {summary.run_id}")
    print(f"Run directory: {summary.run_dir}")
    print(
        f"Cells: {summary.completed_policy_axis_cells}/"
        f"{summary.planned_policy_axis_cells} evaluated; "
        f"missing {summary.missing_policy_axis_cells}; "
        f"resolved {summary.resolved_policy_axis_cells}; "
        f"censored {summary.censored_policy_axis_cells}; "
        f"invalid {summary.invalid_policy_axis_cells}; "
        f"indeterminate {summary.indeterminate_policy_axis_cells}"
    )
    print(
        f"Simulator episodes: total={summary.simulator_episodes_executed}; "
        f"this invocation={summary.simulator_episodes_executed_this_invocation}; "
        f"cache hits/misses: {summary.cache_hits}/{summary.cache_misses}"
    )
    if summary.artifacts:
        print(f"Published tables: {summary.artifacts.get('published_tables')}")
        print(f"Published report: {summary.artifacts.get('published_report')}")
    print(f"Runtime: {elapsed:.2f}s")
    print(f"Complete: {summary.run_complete}")
    if summary.report_generation_error:
        print(
            f"Report generation failed: {summary.report_generation_error}",
            file=sys.stderr,
        )
        return 3
    if summary.budget_limited:
        print(f"Budget-limited: {summary.budget_stop_reason}")
        print(
            "Resume with the same command plus --resume (the run directory is "
            f"{summary.run_dir})."
        )
    return 0 if summary.run_complete else 4


def _status_command(
    config: AblationRunConfig, manifest: dict[str, Any], args: argparse.Namespace
) -> int:
    run_dir = _resolve_run_dir(args, config, manifest)
    stored_manifest, checkpoint = _load_run_state(run_dir)
    counts = checkpoint.get("counts") or {}
    usage = checkpoint.get("usage") or {}
    print(f"Run ID: {stored_manifest['run_id']}")
    print(f"Manifest digest: {stored_manifest['manifest_digest']}")
    print(f"Run directory: {run_dir}")
    print(f"Completeness: {checkpoint.get('completeness')}")
    print(
        f"Cells: planned={counts.get('planned')} "
        f"completed={counts.get('completed')} "
        f"partial={counts.get('partial')} failed={counts.get('failed')} "
        f"pending={counts.get('pending')}"
    )
    print(
        f"Usage: simulator_episodes={usage.get('total_simulator_episodes')} "
        f"cache_hits={usage.get('total_cache_hits')} "
        f"cache_misses={usage.get('total_cache_misses')} "
        f"invocations={usage.get('invocation_count')}"
    )
    for name in ("tables", "figures", "reports", "manifests", "ledgers"):
        path = run_dir / name
        files = sorted(item.name for item in path.glob("*")) if path.is_dir() else []
        print(f"{name}: {len(files)} files" + (f" ({', '.join(files[:4])})" if files else ""))
    can_resume = int(counts.get("completed", 0)) < int(counts.get("planned", 0))
    print(f"Can resume: {can_resume}")
    return 0 if checkpoint.get("completeness") == "complete" else 4


def _report_command(
    config: AblationRunConfig, manifest: dict[str, Any], args: argparse.Namespace
) -> int:
    run_dir = _resolve_run_dir(args, config, manifest)
    stored_manifest, checkpoint = _load_run_state(run_dir)
    verify_manifest(stored_manifest)
    records = _cell_records(run_dir, checkpoint, stored_manifest)
    allow_incomplete = bool(
        args.allow_incomplete_report or config.allow_incomplete_report
    )
    existing_summary_path = run_dir / "tables" / "run_summary.json"
    existing: dict[str, Any] = {}
    if existing_summary_path.is_file():
        existing = json.loads(existing_summary_path.read_text(encoding="utf-8"))
    existing_cache = existing.get("cache") or {}
    existing_execution = existing.get("execution") or {}
    result = generate_report_bundle(
        config,
        stored_manifest,
        records,
        table_dir=run_dir / "tables",
        figure_dir=run_dir / "figures",
        report_dir=run_dir / "reports",
        manifest_dir=run_dir / "manifests",
        ledger_dir=run_dir / "ledgers",
        allow_incomplete=allow_incomplete,
        disturbance_config=load_disturbance_config(),
        execution_summary={
            "runtime_sec": existing_execution.get("runtime_sec"),
            "budget_limited": existing_execution.get(
                "budget_limited",
                checkpoint.get("completeness") != "complete",
            ),
            "budget_stop_reason": existing_execution.get("budget_stop_reason"),
            "invocation_count": (checkpoint.get("usage") or {}).get(
                "invocation_count"
            ),
            "cells_completed_this_invocation": 0,
            "last_simulator_execution_cells_completed": (
                existing_execution.get("last_simulator_execution_cells_completed")
                or existing_execution.get("cells_completed_this_invocation")
            ),
            "runtime_sec_scope": existing_execution.get(
                "runtime_sec_scope", "last_simulator_execution"
            ),
            "cache_hits": existing_cache.get("hits", 0),
            "cache_misses": existing_cache.get("misses", 0),
            "simulator_episodes_executed": existing_cache.get(
                "simulator_episodes_executed", 0
            ),
            "total_simulator_episodes_in_run": existing_cache.get(
                "total_simulator_episodes_in_run",
                (checkpoint.get("usage") or {}).get(
                    "total_simulator_episodes", 0
                ),
            ),
            "replay_invocation": existing_execution.get(
                "replay_invocation", False
            ),
            "invocation_simulator_episodes_executed": 0,
            "invocation_cache_hits": 0,
            "invocation_cache_misses": 0,
        },
        verification_metadata=_load_verification_metadata(
            args, Path(config.output_dir)
        ),
    )
    publish_bundle(run_dir, config.output_dir)
    print(f"Regenerated report: {result['report_path']}")
    print(f"Tables: {run_dir / 'tables'}")
    print(f"Figures: {run_dir / 'figures'}")
    print("No simulator episodes were executed.")
    return 0 if checkpoint.get("completeness") == "complete" else 4


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _verify_command(
    config: AblationRunConfig, manifest: dict[str, Any], args: argparse.Namespace
) -> int:
    run_dir = _resolve_run_dir(args, config, manifest)
    stored_manifest, checkpoint = _load_run_state(run_dir)
    verify_manifest(stored_manifest)
    records = _cell_records(run_dir, checkpoint, stored_manifest)
    planned = planned_cells(config)
    expected_ids = tuple(key.cell_id for key in planned)
    stored_ids = tuple(checkpoint.get("planned_cell_ids", []))
    errors: list[str] = []
    if stored_ids != expected_ids:
        errors.append("checkpoint planned cells do not match the profile")
    completed = checkpoint.get("completed") or {}
    if len(records) != len(completed):
        errors.append("completed cell records are missing or unreadable")
    for cell_id, record in records.items():
        if record.result is None:
            errors.append(f"completed cell {cell_id} has no result")
    tables = run_dir / "tables"
    required_tables = {
        "robustness_radius_matrix.csv": len(expected_ids),
        "robustness_radius_aggregated.csv": config.aggregated_cell_count,
        "paired_sensitivity.csv": config.paired_comparison_count,
        "dr_ablation_ranking.csv": len(config.factors),
        "nominal_performance.csv": len(config.variants)
        * len(config.policy_seeds),
        "external_reference_status.csv": 7,
    }
    loaded_tables: dict[str, list[dict[str, str]]] = {}
    for name, expected in required_tables.items():
        path = tables / name
        if not path.is_file():
            errors.append(f"required table is missing: {path}")
            continue
        rows = _read_csv_rows(path)
        loaded_tables[name] = rows
        if len(rows) != expected:
            errors.append(
                f"{name} has {len(rows)} rows, expected {expected}"
            )
    matrix_rows = loaded_tables.get("robustness_radius_matrix.csv", [])
    if matrix_rows:
        cell_ids = [row["cell_id"] for row in matrix_rows]
        if len(set(cell_ids)) != len(cell_ids):
            errors.append("robustness_radius_matrix.csv has duplicate cell_id rows")
        if tuple(cell_ids) != expected_ids:
            errors.append(
                "robustness_radius_matrix.csv cell order/coverage does not match "
                "the planned matrix"
            )
        if {row["variant"] for row in matrix_rows} != set(config.variants):
            errors.append("matrix variant coverage does not match the profile")
        if {row["disturbance_axis"] for row in matrix_rows} != set(config.axes):
            errors.append("matrix axis coverage does not match the profile")
    aggregate_rows = loaded_tables.get("robustness_radius_aggregated.csv", [])
    if aggregate_rows and {
        (row["variant"], row["disturbance_axis"]) for row in aggregate_rows
    } != {
        (variant, axis)
        for variant in config.variants
        for axis in config.axes
    }:
        errors.append("aggregated matrix has missing or unexpected variant/axis rows")
    paired_rows = loaded_tables.get("paired_sensitivity.csv", [])
    if paired_rows and {row["factor"] for row in paired_rows} != {
        factor.factor for factor in config.factors
    }:
        errors.append("paired sensitivity factor coverage does not match the profile")
    ranking_rows_csv = loaded_tables.get("dr_ablation_ranking.csv", [])
    if ranking_rows_csv and len({row["factor"] for row in ranking_rows_csv}) != len(
        config.factors
    ):
        errors.append("ranking table does not contain five unique factors")
    summary_path = tables / "run_summary.json"
    if not summary_path.is_file():
        errors.append(f"required summary is missing: {summary_path}")
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("run_id") != stored_manifest["run_id"]:
            errors.append("run_summary run_id does not match the manifest")
        if int(summary.get("planned_policy_axis_cells", -1)) != len(expected_ids):
            errors.append("run_summary planned-cell count is inconsistent")
    for figure in (
        "fig1_loo_heatmap.png",
        "fig2_dr_marginal_ranking.png",
        "fig3_survival_curves_with_wilson_ci.png",
        "fig4_nominal_tracking.png",
        "fig5_observation_noise_tracking.png",
    ):
        if not (run_dir / "figures" / figure).is_file():
            errors.append(f"required figure is missing: {figure}")
    if not (run_dir / "reports" / "ABLATION_REPORT.md").is_file():
        errors.append("required Markdown report is missing")
    disturbance = load_disturbance_config()
    for axis in config.axes:
        try:
            protocol = config.evaluation_protocol(axis)
            spec = disturbance.axis(axis)
            ledger = SeedLedger.from_protocol(protocol, spec, severity=0.0)
            expected_ledger = stored_manifest["scientific_identity"][
                "seed_ledger_digests"
            ][axis]
            if ledger.ledger_sha256 != expected_ledger:
                errors.append(f"seed ledger digest mismatch for axis {axis}")
        except (KeyError, ValueError) as exc:
            errors.append(f"seed ledger verification failed for {axis}: {exc}")
    hash_path = run_dir / "manifests" / "artifact_hashes.json"
    if not hash_path.is_file():
        errors.append("artifact hash manifest is missing")
    else:
        payload = json.loads(hash_path.read_text(encoding="utf-8"))
        artifacts = payload.get("artifacts") or {}
        for relative, entry in artifacts.items():
            path = run_dir / relative
            if not path.is_file():
                errors.append(f"hashed artifact is missing: {relative}")
                continue
            import hashlib

            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != entry.get("sha256"):
                errors.append(f"artifact hash mismatch: {relative}")
    if errors:
        print("Verification FAILED")
        for error in errors:
            print(f"  - {error}")
        return 3
    incomplete = len(records) < len(expected_ids)
    print("Verification passed")
    print(
        f"Manifest: {stored_manifest['run_id']} "
        f"({stored_manifest['manifest_digest']})"
    )
    print(
        f"Cells: {len(records)}/{len(expected_ids)}; tables and artifact hashes "
        "consistent"
    )
    if incomplete:
        print("Run is valid but INCOMPLETE; resume before publishing as final.")
        return 4
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.mode in ("status", "report", "verify") and args.run_dir:
            run_dir = Path(args.run_dir).expanduser()
            stored_manifest = load_run_manifest(run_dir / "run_manifest.json")
            config = _config_from_stored_manifest(stored_manifest, args)
            inventory = discover_calibrated_family(
                config.variants,
                config.policy_seeds,
                include_external_reference=False,
            )
            manifest = stored_manifest
        else:
            config, inventory, _contract, _disturbance, manifest = _prepare(args)
        if args.mode == "plan":
            _print_plan(config, inventory, manifest)
            return 0
        if args.mode == "run":
            return _run_command(config, inventory, args)
        if args.mode == "status":
            return _status_command(config, manifest, args)
        if args.mode == "report":
            return _report_command(config, manifest, args)
        if args.mode == "verify":
            return _verify_command(config, manifest, args)
        raise ValueError(f"unknown mode {args.mode!r}")
    except KeyboardInterrupt:
        print(
            "interrupted: completed cells and cache records are preserved; "
            "resume with --resume",
            file=sys.stderr,
        )
        return 130
    except (ValueError, KeyError, FileNotFoundError, CheckpointError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"infrastructure error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
