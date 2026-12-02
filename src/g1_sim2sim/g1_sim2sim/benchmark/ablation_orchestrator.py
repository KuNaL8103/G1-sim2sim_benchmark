"""Resumable full-matrix Task 10 ablation orchestration.

The orchestrator is a sequential composition layer over the existing Task 8
batch evaluator and grid-screened radius solver. It never re-implements the
statistical decision logic and never uses ROS timing for scored results.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..disturbances.config import DisturbanceConfig, load_disturbance_config
from ..disturbances.injector import DisturbanceInjector
from ..sim import G1MujocoSim
from .ablation_config import AblationRunConfig, ExecutionBudget
from .aggregation import (
    build_radius_matrix_rows,
    radius_coverage_counts,
    summarize_batch_episodes,
    summarize_cached_point,
    summarize_nominal_batch,
)
from .bisection import BisectionResult, find_robustness_radius
from .cache import CacheIdentityContext, ResultCache
from .checkpoint import (
    CellKey,
    CellRecord,
    CheckpointError,
    load_cell_record,
    load_or_create_checkpoint,
    planned_cells,
    write_cell_record,
    write_partial_record,
)
from .config import canonical_sha256
from .evaluator import evaluate_policy_batch
from .policy_discovery import PolicyInventory, project_root
from .report_generator import generate_report_bundle
from .run_manifest import (
    build_run_manifest,
    write_artifact_hashes,
    write_json_atomic,
    write_run_manifest,
)
from .seed_ledger import SeedLedger


class _InvocationBudgetStop(RuntimeError):
    pass


@dataclass(slots=True)
class AblationBenchmarkSummary:
    run_id: str
    manifest_digest: str
    profile_id: str
    scope: str
    planned_policy_axis_cells: int
    completed_policy_axis_cells: int
    missing_policy_axis_cells: int
    resolved_policy_axis_cells: int
    invalid_policy_axis_cells: int
    censored_policy_axis_cells: int
    non_monotonic_policy_axis_cells: int
    nominal_failing_policy_axis_cells: int
    indeterminate_policy_axis_cells: int
    status_counts: dict[str, int]
    policy_count: int
    variants: list[str]
    policy_seeds: list[int]
    axes: list[str]
    seed_ledger_digests: dict[str, str]
    cache_hits: int
    cache_misses: int
    simulator_episodes_executed: int
    simulator_episodes_executed_this_invocation: int
    cache_reused_episodes: int
    runtime_sec: float
    run_complete: bool
    budget_limited: bool
    budget_stop_reason: str | None
    run_dir: str
    output_dir: str
    artifacts: dict[str, Any] = field(default_factory=dict)
    reference_policy_status: dict[str, Any] = field(default_factory=dict)
    interpretation_notes: list[str] = field(default_factory=list)
    report_generation_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            key: getattr(self, key)
            for key in self.__dataclass_fields__
        }


SearchFunction = Callable[..., BisectionResult]


def _recover_missing_point_summaries(
    result: BisectionResult,
    cache: ResultCache,
    summaries: dict[float, dict[str, Any]],
    *,
    axis_unit: str,
) -> None:
    """Rebuild probe summaries from batch/episode cache records if needed.

    A search-cache hit returns the radius result without invoking the batch
    evaluator. The underlying episode cache still contains the compact episode
    records, which let report-only reproduction recover mean velocities and push
    event counts without simulating anything.
    """
    for point in result.probed_points:
        key = round(float(point.requested_severity), 12)
        if key in summaries:
            continue
        if not point.batch_result_key:
            continue
        record = cache.get_batch(point.batch_result_key)
        if record is None:
            continue
        episode_keys = record["result"].get("episode_cache_keys") or []
        episodes = [cache.get_episode(str(item)) for item in episode_keys]
        if not episodes or any(item is None for item in episodes):
            continue
        summaries[key] = summarize_cached_point(
            point, episodes, axis_unit=axis_unit  # type: ignore[arg-type]
        )


def _publish_directory(source: Path, destination: Path) -> list[Path]:
    published: list[Path] = []
    if not source.is_dir():
        return published
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        published.append(target)
    return published


def publish_bundle(run_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Copy curated tables/figures/report/manifests/ledgers to stable paths."""
    source = Path(run_dir)
    destination = Path(output_dir)
    copied: dict[str, list[str]] = {}
    for name in ("tables", "figures", "reports", "manifests", "ledgers"):
        copied[name] = [
            str(path)
            for path in _publish_directory(source / name, destination / name)
        ]
    # The report is generated inside the run directory; rewrite its docs link
    # so the curated copy remains clickable at the stable bundle location.
    published_report = destination / "reports" / "ABLATION_REPORT.md"
    if published_report.is_file():
        target = os.path.relpath(
            str(project_root() / "docs" / "ISAAC_REFERENCE.md"),
            str(published_report.parent),
        )
        text = published_report.read_text(encoding="utf-8")
        text = re.sub(
            r"\(([^)]*docs/ISAAC_REFERENCE\.md)\)", f"({target})", text
        )
        text = re.sub(
            r"`([^`]*docs/ISAAC_REFERENCE\.md)`", f"`{target}`", text
        )
        published_report.write_text(text, encoding="utf-8")
    # Recompute hashes with stable bundle-relative keys.
    artifact_paths: list[Path] = []
    for name in ("tables", "figures", "reports", "ledgers"):
        artifact_paths.extend(
            path
            for path in (destination / name).rglob("*")
            if path.is_file()
        )
    manifest_path = destination / "manifests" / "run_manifest.json"
    if manifest_path.is_file():
        artifact_paths.append(manifest_path)
    write_artifact_hashes(
        artifact_paths,
        destination / "manifests" / "artifact_hashes.json",
        base_dir=destination,
    )
    copied["manifests"].append(
        str(destination / "manifests" / "artifact_hashes.json")
    )
    return copied


def _load_records(
    run_dir: Path,
    checkpoint: Any,
    *,
    run_id: str,
    manifest_digest: str,
) -> dict[str, CellRecord]:
    records: dict[str, CellRecord] = {}
    for cell_id in checkpoint.completed:
        records[cell_id] = load_cell_record(
            run_dir,
            cell_id,
            run_id=run_id,
            manifest_digest=manifest_digest,
        )
    return records


def run_full_ablation_benchmark(
    config: AblationRunConfig,
    inventory: PolicyInventory,
    *,
    disturbance_config: DisturbanceConfig | None = None,
    cache: ResultCache | None = None,
    output_dir: str | Path | None = None,
    run_dir: str | Path | None = None,
    resume: bool | None = None,
    execution_budget: ExecutionBudget | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    search_fn: SearchFunction | None = None,
    generate_reports: bool = True,
    verification_metadata: dict[str, Any] | None = None,
) -> AblationBenchmarkSummary:
    """Execute (or resume) the configured calibrated-family matrix."""
    disturbance_config = (
        disturbance_config
        if disturbance_config is not None
        else load_disturbance_config()
    )
    budget = execution_budget or config.execution_budget
    resume_flag = config.resume if resume is None else bool(resume)
    output_root = Path(output_dir or config.output_dir).expanduser()
    cache_root = Path(config.cache_dir).expanduser()
    cache = cache if cache is not None else ResultCache(cache_root)
    search = search_fn or find_robustness_radius
    started = time.perf_counter()

    sim_template: G1MujocoSim | None = None
    if not budget.dry_run:
        sim_template = G1MujocoSim()
        scene_path = sim_template.scene_path
        sim_contract = sim_template.contract
    else:
        from ..sim.mujoco_env import _default_scene_path

        scene_path = _default_scene_path()
        from ..contract import load_contract

        sim_contract = load_contract()

    manifest = build_run_manifest(
        config,
        inventory,
        sim_contract,
        disturbance_config,
        scene_path,
        output_dir=output_root,
        cache_dir=cache_root,
        run_dir=run_dir,
    )
    run_id = manifest["run_id"]
    manifest_digest = manifest["manifest_digest"]
    if run_dir is None:
        run_root = output_root / "runs" / run_id
    else:
        run_root = Path(run_dir).expanduser()
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "ledgers").mkdir(exist_ok=True)
    (run_root / "tables").mkdir(exist_ok=True)
    (run_root / "figures").mkdir(exist_ok=True)
    (run_root / "reports").mkdir(exist_ok=True)
    (run_root / "manifests").mkdir(exist_ok=True)

    # Rebuild with the resolved run directory recorded as execution metadata.
    manifest = build_run_manifest(
        config,
        inventory,
        sim_contract,
        disturbance_config,
        scene_path,
        output_dir=output_root,
        cache_dir=cache_root,
        run_dir=run_root,
    )
    if manifest["manifest_digest"] != manifest_digest:
        raise RuntimeError("scientific run identity changed during setup")
    write_run_manifest(run_root / "run_manifest.json", manifest)
    write_run_manifest(run_root / "manifests" / "run_manifest.json", manifest)

    planned = planned_cells(config)
    checkpoint = load_or_create_checkpoint(
        run_root,
        run_id=run_id,
        manifest_digest=manifest_digest,
        planned=planned,
        resume=resume_flag,
    )
    records = _load_records(
        run_root,
        checkpoint,
        run_id=run_id,
        manifest_digest=manifest_digest,
    )

    implementation_fp = manifest["scientific_identity"]["implementation"][
        "pipeline_behavioral_fingerprint"
    ]
    invocation_episodes = 0
    invocation_hits = 0
    invocation_misses = 0
    invocation_cells = 0
    budget_limited = False
    budget_stop_reason: str | None = None
    sim: G1MujocoSim | None = None
    injector: DisturbanceInjector | None = None
    context_cache: dict[str, CacheIdentityContext] = {}

    def elapsed() -> float:
        return time.perf_counter() - started

    def check_wall_time() -> None:
        nonlocal budget_limited, budget_stop_reason
        if (
            budget.max_wall_time_sec is not None
            and elapsed() > float(budget.max_wall_time_sec)
        ):
            budget_limited = True
            budget_stop_reason = "max_wall_time_sec"
            raise _InvocationBudgetStop(
                f"wall-clock budget {budget.max_wall_time_sec:g} s exhausted"
            )

    def budget_allows_batch() -> None:
        nonlocal budget_limited, budget_stop_reason
        if budget.max_new_episodes is None:
            return
        if invocation_episodes + int(config.n_trials) > int(
            budget.max_new_episodes
        ):
            budget_limited = True
            budget_stop_reason = "max_new_episodes"
            raise _InvocationBudgetStop(
                "max_new_episodes budget cannot fund another "
                f"{config.n_trials}-trial batch"
            )

    def progress(event: dict[str, Any]) -> None:
        if progress_callback is not None:
            progress_callback(event)

    if budget.dry_run:
        summary = _build_summary(
            config=config,
            manifest=manifest,
            checkpoint=checkpoint,
            records=records,
            checkpoint_records=records,
            inventory=inventory,
            run_root=run_root,
            output_root=output_root,
            runtime=elapsed(),
            cache_hits=checkpoint.total_cache_hits,
            cache_misses=checkpoint.total_cache_misses,
            simulator_episodes=checkpoint.total_simulator_episodes,
            simulator_episodes_this_invocation=0,
            budget_limited=False,
            budget_stop_reason="dry_run",
            artifacts={},
            interpretation_notes=["Dry run: no episodes were simulated."],
            report_error=None,
        )
        return summary

    assert sim_template is not None
    sim = sim_template
    injector = DisturbanceInjector(sim, disturbance_config)
    runners: dict[tuple[str, int], Any] = {}

    try:
        for key in planned:
            cell_id = key.cell_id
            if cell_id in checkpoint.completed:
                records.setdefault(
                    cell_id,
                    load_cell_record(
                        run_root,
                        cell_id,
                        run_id=run_id,
                        manifest_digest=manifest_digest,
                    ),
                )
                progress(
                    {
                        "event": "skip_completed",
                        "cell_id": cell_id,
                        "completed": len(records),
                        "planned": len(planned),
                    }
                )
                continue
            if budget.max_cells is not None and invocation_cells >= int(
                budget.max_cells
            ):
                budget_limited = True
                budget_stop_reason = "max_cells"
                break
            check_wall_time()
            if (
                budget.max_new_episodes is not None
                and invocation_episodes + int(config.n_trials)
                > int(budget.max_new_episodes)
            ):
                budget_limited = True
                budget_stop_reason = "max_new_episodes"
                break

            artifact = inventory.artifact(key.variant, key.policy_seed)
            runner_key = (key.variant, int(key.policy_seed))
            runner = runners.get(runner_key)
            if runner is None:
                runner = inventory.runner_for(artifact, contract=sim.contract)
                runners[runner_key] = runner
            context_key = (
                f"{key.variant}:{key.policy_seed}:"
                f"{artifact.onnx_sha256}"
            )
            cache_context = context_cache.get(context_key)
            if cache_context is None:
                cache_context = CacheIdentityContext.from_sim_runner(
                    sim, runner, disturbance_config
                )
                context_cache[context_key] = cache_context

            axis_spec = disturbance_config.axis(key.axis)
            protocol = config.evaluation_protocol(key.axis)
            ledger = SeedLedger.from_protocol(
                protocol, axis_spec, severity=axis_spec.severity_min
            )
            point_summaries: dict[float, dict[str, Any]] = {}
            cell_episodes = 0
            cell_hits = 0
            cell_misses = 0
            nominal_summary: dict[str, Any] | None = None

            progress(
                {
                    "event": "cell_start",
                    "cell_id": cell_id,
                    "variant": key.variant,
                    "policy_seed": key.policy_seed,
                    "axis": key.axis,
                    "completed": len(records),
                    "planned": len(planned),
                }
            )

            try:
                budget_allows_batch()
                nominal_batch = evaluate_policy_batch(
                    sim,
                    runner,
                    axis_spec,
                    axis_spec.severity_min,
                    protocol,
                    seed_ledger=ledger,
                    cache=cache,
                    cache_context=cache_context,
                    disturbance_config=disturbance_config,
                )
                invocation_episodes += nominal_batch.simulator_episodes_executed
                invocation_hits += nominal_batch.cache_hits
                invocation_misses += nominal_batch.cache_misses
                cell_episodes += nominal_batch.simulator_episodes_executed
                cell_hits += nominal_batch.cache_hits
                cell_misses += nominal_batch.cache_misses
                nominal_summary = summarize_nominal_batch(nominal_batch)
                point_summaries[round(nominal_batch.requested_severity, 12)] = (
                    summarize_batch_episodes(nominal_batch)
                )

                def evaluate_batch(severity: float) -> Any:
                    nonlocal invocation_episodes, invocation_hits
                    nonlocal invocation_misses, cell_episodes
                    nonlocal cell_hits, cell_misses
                    check_wall_time()
                    budget_allows_batch()
                    batch = evaluate_policy_batch(
                        sim,
                        runner,
                        axis_spec,
                        severity,
                        protocol,
                        seed_ledger=ledger,
                        cache=cache,
                        cache_context=cache_context,
                        disturbance_config=disturbance_config,
                    )
                    invocation_episodes += batch.simulator_episodes_executed
                    invocation_hits += batch.cache_hits
                    invocation_misses += batch.cache_misses
                    cell_episodes += batch.simulator_episodes_executed
                    cell_hits += batch.cache_hits
                    cell_misses += batch.cache_misses
                    point_summaries[round(float(severity), 12)] = (
                        summarize_batch_episodes(batch)
                    )
                    return batch

                result = search(
                    sim,
                    runner,
                    axis_spec,
                    protocol,
                    seed_ledger=ledger,
                    cache=cache,
                    search=config.search,
                    evaluate_batch=evaluate_batch,
                    cache_context=cache_context,
                    disturbance_config=disturbance_config,
                )
                _recover_missing_point_summaries(
                    result, cache, point_summaries, axis_unit=axis_spec.unit
                )
                record = CellRecord(
                    run_id=run_id,
                    manifest_digest=manifest_digest,
                    cell_id=cell_id,
                    variant_name=key.variant,
                    policy_seed=key.policy_seed,
                    axis_name=key.axis,
                    policy_id=artifact.policy_id,
                    policy_sha256=artifact.onnx_sha256,
                    state="completed",
                    result=result.to_dict(),
                    point_summaries=[
                        point_summaries[severity]
                        for severity in sorted(point_summaries)
                    ],
                    nominal_summary=nominal_summary,
                    implementation_fingerprint=implementation_fp,
                )
                write_cell_record(run_root, record)
                checkpoint.record_cell(
                    record,
                    new_episodes=cell_episodes,
                    cache_hits=cell_hits,
                    cache_misses=cell_misses,
                )
                checkpoint.save(run_root)
                records[cell_id] = record
                invocation_cells += 1
                progress(
                    {
                        "event": "cell_complete",
                        "cell_id": cell_id,
                        "status": result.status,
                        "radius": result.robustness_radius,
                        "normalized_radius": result.normalized_radius,
                        "new_episodes": cell_episodes,
                        "cache_hits": cell_hits,
                        "completed": len(records),
                        "planned": len(planned),
                        "elapsed_sec": elapsed(),
                    }
                )
                if budget.stop_after_cell:
                    budget_limited = True
                    budget_stop_reason = "stop_after_cell"
                    break
            except _InvocationBudgetStop as exc:
                budget_limited = True
                budget_stop_reason = budget_stop_reason or str(exc)
                partial = CellRecord(
                    run_id=run_id,
                    manifest_digest=manifest_digest,
                    cell_id=cell_id,
                    variant_name=key.variant,
                    policy_seed=key.policy_seed,
                    axis_name=key.axis,
                    policy_id=artifact.policy_id,
                    policy_sha256=artifact.onnx_sha256,
                    state="partial",
                    result=None,
                    point_summaries=[
                        point_summaries[severity]
                        for severity in sorted(point_summaries)
                    ],
                    nominal_summary=nominal_summary,
                    implementation_fingerprint=implementation_fp,
                )
                write_partial_record(run_root, partial)
                checkpoint.record_partial(
                    partial,
                    reason=budget_stop_reason or "budget_exhausted",
                    new_episodes=cell_episodes,
                    cache_hits=cell_hits,
                    cache_misses=cell_misses,
                )
                checkpoint.save(run_root)
                progress(
                    {
                        "event": "budget_stop",
                        "cell_id": cell_id,
                        "reason": budget_stop_reason,
                        "completed": len(records),
                        "planned": len(planned),
                    }
                )
                break
            except KeyboardInterrupt:
                checkpoint.save(run_root)
                raise
            except Exception as exc:
                checkpoint.record_failed(cell_id, f"{type(exc).__name__}: {exc}")
                checkpoint.save(run_root)
                progress(
                    {
                        "event": "cell_failed",
                        "cell_id": cell_id,
                        "error": f"{type(exc).__name__}: {exc}",
                        "completed": len(records),
                        "planned": len(planned),
                    }
                )
                raise
    finally:
        if injector is not None:
            injector.clear_disturbances()
        if sim is not None and injector is not None:
            sim.detach_disturbance(injector)

    checkpoint.save(run_root)
    artifacts: dict[str, Any] = {}
    report_error: str | None = None
    prior_execution: dict[str, Any] = {}
    prior_cache: dict[str, Any] = {}
    prior_summary_path = run_root / "tables" / "run_summary.json"
    if prior_summary_path.is_file():
        try:
            prior_summary = json.loads(
                prior_summary_path.read_text(encoding="utf-8")
            )
            prior_execution = dict(prior_summary.get("execution") or {})
            prior_cache = dict(prior_summary.get("cache") or {})
        except (OSError, json.JSONDecodeError):
            prior_execution = {}
            prior_cache = {}
    replay_invocation = invocation_cells == 0 and invocation_episodes == 0
    if replay_invocation and prior_summary_path.is_file():
        execution_summary = {
            "runtime_sec": prior_execution.get("runtime_sec"),
            "budget_limited": prior_execution.get("budget_limited", False),
            "budget_stop_reason": prior_execution.get("budget_stop_reason"),
            "invocation_count": prior_execution.get("invocation_count"),
            "cells_completed_this_invocation": 0,
            "last_simulator_execution_cells_completed": prior_execution.get(
                "cells_completed_this_invocation"
            ),
            "runtime_sec_scope": "last_simulator_execution",
            # A replay is not a new simulator execution; keep the last real
            # measured counters rather than overwriting them with zero.
            "cache_hits": prior_cache.get("hits", 0),
            "cache_misses": prior_cache.get("misses", 0),
            "simulator_episodes_executed": prior_cache.get(
                "simulator_episodes_executed", 0
            ),
            "total_simulator_episodes_in_run": (
                checkpoint.total_simulator_episodes
            ),
            "invocation_simulator_episodes_executed": invocation_episodes,
            "invocation_cache_hits": invocation_hits,
            "invocation_cache_misses": invocation_misses,
            "replay_invocation": True,
        }
    else:
        execution_summary = {
            "runtime_sec": elapsed(),
            "runtime_sec_scope": "this_simulator_execution",
            "budget_limited": budget_limited,
            "budget_stop_reason": budget_stop_reason,
            "invocation_count": checkpoint.invocation_count,
            "cells_completed_this_invocation": invocation_cells,
            "last_simulator_execution_cells_completed": None,
            "cache_hits": invocation_hits,
            "cache_misses": invocation_misses,
            "simulator_episodes_executed": invocation_episodes,
            "total_simulator_episodes_in_run": (
                checkpoint.total_simulator_episodes
            ),
            "invocation_simulator_episodes_executed": invocation_episodes,
            "invocation_cache_hits": invocation_hits,
            "invocation_cache_misses": invocation_misses,
            "replay_invocation": False,
        }
    if generate_reports:
        try:
            report_result = generate_report_bundle(
                config,
                manifest,
                records,
                table_dir=run_root / "tables",
                figure_dir=run_root / "figures",
                report_dir=run_root / "reports",
                manifest_dir=run_root / "manifests",
                ledger_dir=run_root / "ledgers",
                allow_incomplete=bool(config.allow_incomplete_report),
                inventory=inventory,
                disturbance_config=disturbance_config,
                execution_summary=execution_summary,
                verification_metadata=verification_metadata,
            )
            artifacts = {
                "run_tables": str(run_root / "tables"),
                "run_figures": str(run_root / "figures"),
                "run_report": str(report_result["report_path"]),
                "run_manifest": str(run_root / "manifests" / "run_manifest.json"),
                "run_artifact_hashes": str(
                    run_root / "manifests" / "artifact_hashes.json"
                ),
                "figure_paths": [
                    str(path) for path in report_result["figure_paths"]
                ],
            }
            published = publish_bundle(run_root, output_root)
            artifacts["published"] = published
            artifacts["published_tables"] = str(output_root / "tables")
            artifacts["published_figures"] = str(output_root / "figures")
            artifacts["published_report"] = str(
                output_root / "reports" / "ABLATION_REPORT.md"
            )
            artifacts["published_manifest"] = str(
                output_root / "manifests" / "run_manifest.json"
            )
            artifacts["published_artifact_hashes"] = str(
                output_root / "manifests" / "artifact_hashes.json"
            )
        except Exception as exc:
            report_error = f"{type(exc).__name__}: {exc}"
    notes = [
        "Quantitative results use deterministic lockstep only.",
        "Calibrated controller configurations are not independent RL-training replicates.",
        "Censored scores do not identify exact physical limits.",
        "No causal training-factor attribution is supported.",
    ]
    if report_error:
        notes.append(f"Report generation incomplete: {report_error}")
    return _build_summary(
        config=config,
        manifest=manifest,
        checkpoint=checkpoint,
        records=records,
        checkpoint_records=records,
        inventory=inventory,
        run_root=run_root,
        output_root=output_root,
        runtime=elapsed(),
        cache_hits=checkpoint.total_cache_hits,
        cache_misses=checkpoint.total_cache_misses,
        simulator_episodes=checkpoint.total_simulator_episodes,
        simulator_episodes_this_invocation=invocation_episodes,
        budget_limited=budget_limited,
        budget_stop_reason=budget_stop_reason,
        artifacts=artifacts,
        interpretation_notes=notes,
        report_error=report_error,
    )


def _build_summary(
    *,
    config: AblationRunConfig,
    manifest: dict[str, Any],
    checkpoint: Any,
    records: dict[str, CellRecord],
    checkpoint_records: dict[str, CellRecord],
    inventory: PolicyInventory,
    run_root: Path,
    output_root: Path,
    runtime: float,
    cache_hits: int,
    cache_misses: int,
    simulator_episodes: int,
    simulator_episodes_this_invocation: int,
    budget_limited: bool,
    budget_stop_reason: str | None,
    artifacts: dict[str, Any],
    interpretation_notes: list[str],
    report_error: str | None = None,
) -> AblationBenchmarkSummary:
    disturbance_config = load_disturbance_config()
    matrix_rows = build_radius_matrix_rows(
        config, inventory, checkpoint_records, disturbance_config
    )
    counts = radius_coverage_counts(matrix_rows)
    completed = sum(
        1 for row in matrix_rows if row["cell_state"] == "evaluated"
    )
    resolved = sum(
        1 for row in matrix_rows if row["scientifically_resolved"]
    )
    return AblationBenchmarkSummary(
        run_id=manifest["run_id"],
        manifest_digest=manifest["manifest_digest"],
        profile_id=config.profile_id,
        scope=config.scope,
        planned_policy_axis_cells=len(matrix_rows),
        completed_policy_axis_cells=completed,
        missing_policy_axis_cells=len(matrix_rows) - completed,
        resolved_policy_axis_cells=resolved,
        invalid_policy_axis_cells=counts.get("invalid", 0),
        censored_policy_axis_cells=sum(
            1 for row in matrix_rows if row["upper_bound_censored"]
        ),
        non_monotonic_policy_axis_cells=sum(
            1 for row in matrix_rows if row["monotonicity_violated"]
        ),
        nominal_failing_policy_axis_cells=counts.get("nominal_failed", 0),
        indeterminate_policy_axis_cells=counts.get("indeterminate", 0),
        status_counts=counts,
        policy_count=len(inventory.artifacts),
        variants=list(config.variants),
        policy_seeds=list(config.policy_seeds),
        axes=list(config.axes),
        seed_ledger_digests=dict(
            manifest["scientific_identity"]["seed_ledger_digests"]
        ),
        cache_hits=int(cache_hits),
        cache_misses=int(cache_misses),
        simulator_episodes_executed=int(simulator_episodes),
        simulator_episodes_executed_this_invocation=int(
            simulator_episodes_this_invocation
        ),
        cache_reused_episodes=int(cache_hits),
        runtime_sec=float(runtime),
        run_complete=checkpoint.complete,
        budget_limited=bool(budget_limited),
        budget_stop_reason=budget_stop_reason,
        run_dir=str(run_root),
        output_dir=str(output_root),
        artifacts=artifacts,
        reference_policy_status=dict(inventory.groups),
        interpretation_notes=list(interpretation_notes),
        report_generation_error=report_error,
    )
