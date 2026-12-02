"""CLI for deterministic statistical evaluation and robustness-radius search."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from ..disturbances.config import DisturbanceConfig, load_disturbance_config
from ..disturbances.injector import DisturbanceInjector
from ..disturbances.smoke_eval import resolve_onnx_path
from ..inference import OnnxPolicyRunner
from ..sim import G1MujocoSim
from .bisection import BisectionResult, find_robustness_radius
from .cache import ResultCache
from .config import (
    BenchmarkConfig,
    CommandBounds,
    EvaluationProtocol,
    ScenarioProfile,
    SearchConfig,
    TrackingThresholds,
    benchmark_preset_names,
    load_benchmark_config,
)
from .criteria import evaluate_acceptance
from .evaluator import BatchEvaluationResult, evaluate_policy_batch
from .seed_ledger import SeedLedger

SCHEMA_VERSION = "1.0"


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--preset",
        choices=benchmark_preset_names(),
        default="development",
    )
    parser.add_argument("--config", default="", help="benchmark preset YAML path")
    parser.add_argument("--policy-variant", default="full_dr")
    parser.add_argument("--policy-seed", type=int, default=101)
    parser.add_argument("--onnx-path", default="")
    parser.add_argument(
        "--external-contract",
        default="",
        help="validated external policy contract; switches to the external adapter",
    )
    parser.add_argument(
        "--allow-unverified-provenance",
        action="store_true",
        help="permit an external contract whose provenance is unverified",
    )
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="permit a synthetic fixture (never genuine transfer evidence)",
    )
    parser.add_argument("--axis", default=None)
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--master-seed", type=int, default=None)
    parser.add_argument(
        "--scenario-profile",
        choices=["fixed_forward", "sampled_forward", "sampled_multi_axis"],
        default=None,
    )
    parser.add_argument("--vx", type=float, default=None)
    parser.add_argument("--vy", type=float, default=None)
    parser.add_argument("--wz", type=float, default=None)
    parser.add_argument("--max-fall-rate", type=float, default=None)
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument(
        "--acceptance-mode",
        choices=["empirical", "wilson_upper"],
        default=None,
    )
    parser.add_argument("--screening-points", type=int, default=None)
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--max-evaluations", type=int, default=None)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--ledger-output", type=Path, default=None)
    parser.add_argument("--disturbance-config", default="")
    parser.add_argument("--max-vx-rmse", type=float, default=None)
    parser.add_argument("--max-vy-rmse", type=float, default=None)
    parser.add_argument("--max-wz-rmse", type=float, default=None)
    parser.add_argument("--verbose", action="store_true")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Deterministic lockstep statistical benchmark for the 23-DoF G1. "
            "Physical falls are legitimate experiment outcomes."
        )
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)
    evaluate = subparsers.add_parser(
        "evaluate", help="evaluate one policy at one disturbance severity"
    )
    _add_common_arguments(evaluate)
    evaluate.add_argument("--severity", type=float, default=None)
    radius = subparsers.add_parser(
        "radius", help="estimate one policy's robustness radius on one axis"
    )
    _add_common_arguments(radius)
    radius.add_argument("--severity", type=float, default=None)
    return parser


def _build_scenario_profile(
    current: ScenarioProfile, args: argparse.Namespace
) -> ScenarioProfile:
    profile_name = args.scenario_profile
    command_values = (args.vx, args.vy, args.wz)
    has_command_override = any(value is not None for value in command_values)

    if profile_name is None:
        if has_command_override:
            if current.name != "fixed_forward":
                raise ValueError(
                    "fixed command overrides require "
                    "--scenario-profile fixed_forward; sampled profiles define "
                    "their own command distribution"
                )
            fixed = list(current.fixed_command or (0.3, 0.0, 0.0))
            for index, value in enumerate(command_values):
                if value is not None:
                    fixed[index] = float(value)
            return ScenarioProfile(
                name="fixed_forward",
                fixed_command=tuple(fixed),
                initial_state_strategy="nominal",
            )
        return current

    if profile_name == "fixed_forward":
        base = (
            current.fixed_command
            if current.name == "fixed_forward" and current.fixed_command is not None
            else (0.3, 0.0, 0.0)
        )
        fixed = list(base)
        for index, value in enumerate(command_values):
            if value is not None:
                fixed[index] = float(value)
        return ScenarioProfile(
            name="fixed_forward",
            fixed_command=tuple(fixed),
            initial_state_strategy="nominal",
        )

    if has_command_override:
        raise ValueError(
            "sampled scenario profiles do not accept --vx/--vy/--wz; use "
            "--scenario-profile fixed_forward for explicit commands"
        )

    if profile_name == "sampled_forward":
        bounds = (
            current.command_bounds
            if current.name == "sampled_forward"
            else CommandBounds(vx=(0.15, 0.45), vy=(0.0, 0.0), wz=(0.0, 0.0))
        )
        return ScenarioProfile(
            name="sampled_forward",
            command_bounds=bounds,
            initial_state_strategy="nominal",
        )

    bounds = (
        current.command_bounds
        if current.name == "sampled_multi_axis"
        else CommandBounds(
            vx=(-0.2, 0.4), vy=(-0.1, 0.1), wz=(-0.3, 0.3)
        )
    )
    return ScenarioProfile(
        name="sampled_multi_axis",
        command_bounds=bounds,
        initial_state_strategy="nominal",
    )


def _tracking_thresholds(
    current: TrackingThresholds | None, args: argparse.Namespace
) -> TrackingThresholds | None:
    values = (args.max_vx_rmse, args.max_vy_rmse, args.max_wz_rmse)
    if all(value is None for value in values):
        return current
    if any(value is None for value in values):
        raise ValueError(
            "tracking qualification requires all of --max-vx-rmse, "
            "--max-vy-rmse, and --max-wz-rmse"
        )
    return TrackingThresholds(
        max_vx_rmse=float(args.max_vx_rmse),
        max_vy_rmse=float(args.max_vy_rmse),
        max_wz_rmse=float(args.max_wz_rmse),
        description="Explicit CLI tracking qualification thresholds",
    )


def _apply_overrides(
    config: BenchmarkConfig, args: argparse.Namespace
) -> tuple[BenchmarkConfig, DisturbanceConfig, Any]:
    disturbance_path = args.disturbance_config or config.disturbance_config_path
    if disturbance_path:
        config = BenchmarkConfig.model_validate(
            {
                **config.model_dump(mode="python"),
                "disturbance_config_path": disturbance_path,
            }
        )
    disturbance_config = load_disturbance_config(
        config.disturbance_config_path or None
    )
    axis_name = args.axis or config.protocol.axis_name
    axis_spec = disturbance_config.axis(axis_name)
    if args.mode == "evaluate":
        severity = (
            config.protocol.severity
            if args.severity is None
            else float(args.severity)
        )
    else:
        if args.severity is not None:
            raise ValueError("--severity is only valid for the evaluate mode")
        severity = axis_spec.severity_min
    axis_spec.validate_severity(severity)

    profile = _build_scenario_profile(
        config.protocol.scenario_profile, args
    )
    tracking = _tracking_thresholds(
        config.protocol.tracking_thresholds, args
    )
    protocol_updates: dict[str, Any] = {
        "axis_name": axis_name,
        "severity": float(severity),
        "scenario_profile": profile,
        "tracking_thresholds": tracking,
    }
    if args.n_trials is not None:
        protocol_updates["n_trials"] = int(args.n_trials)
    if args.duration is not None:
        protocol_updates["duration_sec"] = float(args.duration)
    if args.master_seed is not None:
        protocol_updates["master_seed"] = int(args.master_seed)
    if args.max_fall_rate is not None:
        protocol_updates["max_fall_rate"] = float(args.max_fall_rate)
    if args.confidence is not None:
        protocol_updates["confidence"] = float(args.confidence)
    if args.acceptance_mode is not None:
        protocol_updates["acceptance_mode"] = args.acceptance_mode
    if args.cache_dir:
        protocol_updates["cache_dir"] = args.cache_dir

    protocol = config.protocol.with_overrides(**protocol_updates)
    search_updates = config.search.model_dump(mode="python")
    if args.screening_points is not None:
        search_updates["screening_points"] = int(args.screening_points)
    if args.tol is not None:
        search_updates["tol"] = float(args.tol)
    if args.max_iter is not None:
        search_updates["max_iterations"] = int(args.max_iter)
    if args.max_evaluations is not None:
        search_updates["max_evaluations"] = int(args.max_evaluations)
    search = SearchConfig.model_validate(search_updates)

    updated = BenchmarkConfig.model_validate(
        {
            **config.model_dump(mode="python"),
            "protocol": protocol.model_dump(mode="python"),
            "search": search.model_dump(mode="python"),
            "disturbance_config_path": config.disturbance_config_path,
        }
    )
    return updated, disturbance_config, axis_spec


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _write_ledger(ledger: SeedLedger, path: Path) -> None:
    output = Path(path).expanduser()
    if output.suffix.lower() == ".csv":
        ledger.export_csv(output)
    else:
        ledger.export_json(output)


def _print_evaluate_summary(
    result: BatchEvaluationResult,
    decision: Any,
    protocol: EvaluationProtocol,
    elapsed: float,
    cache: ResultCache | None,
) -> None:
    metrics = result.batch_metrics
    print(
        f"Policy: {result.policy_id} ({result.variant_name}), "
        f"seed={result.policy_seed}, sha256={result.policy_sha256}"
    )
    print(f"Provenance: {result.policy_provenance}")
    print(
        f"Protocol: {protocol.protocol_id} v{protocol.protocol_version}; "
        f"profile={protocol.scenario_profile.name}; "
        f"n_trials={protocol.n_trials}; requested={protocol.duration_sec:.3f}s; "
        f"effective={result.effective_duration_sec:.3f}s"
    )
    print(
        f"Disturbance: axis={result.axis_name} "
        f"requested={result.requested_severity:.6g} "
        f"effective={result.effective_severity:.6g} {result.axis_unit}"
    )
    print(
        f"Trials: requested={metrics.n_requested} attempted={metrics.n_attempted} "
        f"valid={metrics.n_valid} invalid={metrics.n_invalid} "
        f"completed={metrics.n_completed} falls={metrics.n_falls}"
    )
    print(
        f"Failure categories: numerical={metrics.n_numerical_failures} "
        f"inference={metrics.n_inference_errors} "
        f"simulation={metrics.n_simulation_errors} missing={metrics.n_missing}"
    )
    print(
        f"Fall rate: {metrics.fall_rate} "
        f"(Wilson {metrics.wilson_ci_low}, {metrics.wilson_ci_high}; "
        f"applicable={metrics.wilson_applicable})"
    )
    print(
        f"Statistical interpretation: {metrics.statistical_interpretation}; "
        f"batch_valid={metrics.batch_valid}"
    )
    print(
        f"Observed horizon-limited survival time: "
        f"mean={metrics.mean_survival_time} std={metrics.std_survival_time} "
        f"median={metrics.median_survival_time} min={metrics.min_survival_time}"
    )
    print(
        f"RMSE valid episodes: vx={metrics.valid_vx_rmse_mean} "
        f"vy={metrics.valid_vy_rmse_mean} wz={metrics.valid_wz_rmse_mean}"
    )
    print(
        f"RMSE completed-only: vx={metrics.completed_vx_rmse_mean} "
        f"vy={metrics.completed_vy_rmse_mean} wz={metrics.completed_wz_rmse_mean} "
        f"(survivor-only RMSE can be biased)"
    )
    print(
        f"Mean achieved velocity: vx={_mean_episode_field(result, 'mean_vx')} "
        f"vy={_mean_episode_field(result, 'mean_vy')} "
        f"wz={_mean_episode_field(result, 'mean_wz')}"
    )
    print(f"Tracking status: {metrics.tracking_status}")
    print(
        f"Acceptance: status={decision.status} accepted={decision.accepted} "
        f"mode={decision.acceptance_mode}"
    )
    if decision.notes:
        for note in decision.notes:
            print(f"  note: {note}")
    print(
        f"Cache: hits={result.cache_hits} misses={result.cache_misses} "
        f"simulator_episodes={result.simulator_episodes_executed} "
        f"batch_key={result.batch_result_key}"
    )
    if cache is not None:
        print(f"Cache dir: {cache.root}; disk={cache.disk_usage_bytes()} bytes")
    print(f"Runtime: {elapsed:.3f}s")


def _mean_episode_field(result: BatchEvaluationResult, name: str) -> float | None:
    values = [
        float(getattr(episode, name))
        for episode in result.episodes
        if getattr(episode, name) is not None
    ]
    return float(sum(values) / len(values)) if values else None


def _print_radius_table(result: BisectionResult) -> None:
    print(
        f"{'Severity':>12s} {'Effective':>12s} {'Falls/Trials':>14s} "
        f"{'Fall rate':>10s} {'Wilson interval':>22s} {'Decision':>18s}"
    )
    for point in sorted(result.probed_points, key=lambda item: item.requested_severity):
        metrics = point.metrics
        decision = point.decision
        falls = metrics.get("n_falls", 0)
        valid = metrics.get("n_valid", 0)
        fall_rate = metrics.get("fall_rate")
        low = metrics.get("wilson_ci_low")
        high = metrics.get("wilson_ci_high")
        interval = (
            "n/a"
            if low is None or high is None
            else f"[{low:.4f}, {high:.4f}]"
        )
        print(
            f"{point.requested_severity:12.5f} "
            f"{point.effective_severity:12.5f} "
            f"{str(falls) + '/' + str(valid):>14s} "
            f"{'n/a' if fall_rate is None else f'{fall_rate:.4f}':>10s} "
            f"{interval:>22s} "
            f"{decision.get('status', 'unknown'):>18s}"
        )


def _print_radius_summary(result: BisectionResult, elapsed: float) -> None:
    print()
    print(f"Policy: {result.policy_id} ({result.variant_name})")
    print(f"Provenance: {result.policy_provenance}")
    print(
        f"Axis: {result.axis_name} ({result.axis_unit}); "
        f"endpoint={result.endpoint_type}; mode={result.acceptance_mode}"
    )
    print(
        f"Status: {result.status}; termination={result.termination_reason}; "
        f"nominal_passed={result.nominal_passed}; "
        f"nominal_tracking={result.nominal_tracking_status}"
    )
    print(
        f"Radius: {result.robustness_radius} {result.axis_unit}; "
        f"normalized={result.normalized_radius}; "
        f"bracket=({result.last_passing_severity}, "
        f"{result.first_failing_severity}); "
        f"normalized_width={result.normalized_bracket_width}"
    )
    print(
        f"Censored={result.upper_bound_censored}; "
        f"monotonicity_violated={result.monotonicity_violated}; "
        f"largest_tested_passing={result.largest_tested_passing_severity}"
    )
    print(
        f"Evaluations: unique={result.n_unique_evaluations}; "
        f"refinement_iterations={result.n_refinement_iterations}; "
        f"simulator_episodes={result.simulator_episodes_executed}"
    )
    print(
        f"Cache: hits={result.cache_hits} misses={result.cache_misses} "
        f"search_cache_hit={result.cache_hit}"
    )
    for note in result.interpretation_notes:
        print(f"  note: {note}")
    print(f"Runtime: {elapsed:.3f}s")


def _prepare_runtime(
    config: BenchmarkConfig,
    args: argparse.Namespace,
    disturbance_config: DisturbanceConfig,
) -> tuple[
    G1MujocoSim,
    DisturbanceInjector,
    Any,
    ResultCache | None,
]:
    if args.external_contract:
        from ..adapters import IsaacLabPolicyAdapter

        if not args.onnx_path:
            raise ValueError(
                "--external-contract requires --onnx-path for the external artifact"
            )
        runner = IsaacLabPolicyAdapter(
            args.onnx_path,
            args.external_contract,
            allow_unverified_provenance=args.allow_unverified_provenance,
        )
        if (
            runner.external_contract.identity.policy_provenance
            == "synthetic_adapter_fixture"
            and not args.allow_synthetic
        ):
            raise ValueError(
                "refusing to score a synthetic adapter fixture without "
                "--allow-synthetic"
            )
    else:
        onnx_path = resolve_onnx_path(
            args.policy_variant,
            args.policy_seed,
            args.onnx_path or None,
        )
        runner = OnnxPolicyRunner(onnx_path)
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, disturbance_config)
    cache = None if args.no_cache else ResultCache(config.protocol.cache_dir)
    return sim, injector, runner, cache


def _print_verbose(args: argparse.Namespace, config: BenchmarkConfig) -> None:
    if not args.verbose:
        return
    print(
        f"Preset: {config.preset}; protocol_sha256={config.protocol.digest()}; "
        f"search={config.search.model_dump(mode='json')}; "
        f"cache_dir={config.protocol.cache_dir}"
    )


def _run_evaluate(
    args: argparse.Namespace,
) -> int:
    started = time.perf_counter()
    config, disturbance_config, axis_spec = _apply_overrides(
        load_benchmark_config(args.preset, args.config or None), args
    )
    _print_verbose(args, config)
    severity = config.protocol.severity
    ledger = SeedLedger.from_protocol(
        config.protocol, axis_spec, severity=severity
    )
    sim = injector = runner = cache = None
    try:
        sim, injector, runner, cache = _prepare_runtime(
            config, args, disturbance_config
        )
        result = evaluate_policy_batch(
            sim,
            runner,
            axis_spec,
            severity,
            config.protocol,
            seed_ledger=ledger,
            cache=cache,
            disturbance_config=disturbance_config,
        )
        decision = evaluate_acceptance(
            result.batch_metrics,
            config.protocol.max_fall_rate,
            config.protocol.acceptance_mode,
            config.protocol.tracking_thresholds,
        )
        elapsed = time.perf_counter() - started
        _print_evaluate_summary(result, decision, config.protocol, elapsed, cache)
        if args.ledger_output is not None:
            _write_ledger(ledger, args.ledger_output)
            print(f"Wrote seed ledger to {args.ledger_output}")
        if args.output is not None:
            _write_json(
                args.output,
                {
                    "schema_version": SCHEMA_VERSION,
                    "preset": config.preset,
                    "protocol": config.protocol.to_dict(),
                    "search": config.search.model_dump(mode="json"),
                    "batch_result": result.to_dict(),
                    "acceptance": decision.to_dict(),
                    "cache_dir": None if cache is None else str(cache.root),
                },
            )
            print(f"Wrote evaluation result to {args.output}")
        if not result.batch_complete or result.batch_metrics.n_invalid > 0:
            return 3
        return 0
    finally:
        if sim is not None and injector is not None:
            injector.clear_disturbances()
            sim.detach_disturbance(injector)


def _run_radius(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    config, disturbance_config, axis_spec = _apply_overrides(
        load_benchmark_config(args.preset, args.config or None), args
    )
    _print_verbose(args, config)
    ledger = SeedLedger.from_protocol(
        config.protocol, axis_spec, severity=axis_spec.severity_min
    )
    sim = injector = runner = cache = None
    try:
        sim, injector, runner, cache = _prepare_runtime(
            config, args, disturbance_config
        )
        result = find_robustness_radius(
            sim,
            runner,
            axis_spec,
            config.protocol,
            seed_ledger=ledger,
            cache=cache,
            search=config.search,
            disturbance_config=disturbance_config,
        )
        elapsed = time.perf_counter() - started
        _print_radius_table(result)
        _print_radius_summary(result, elapsed)
        if args.ledger_output is not None:
            _write_ledger(ledger, args.ledger_output)
            print(f"Wrote seed ledger to {args.ledger_output}")
        if args.output is not None:
            _write_json(
                args.output,
                {
                    "schema_version": SCHEMA_VERSION,
                    "preset": config.preset,
                    "protocol": config.protocol.to_dict(),
                    "search": config.search.model_dump(mode="json"),
                    "bisection_result": result.to_dict(),
                    "cache_dir": None if cache is None else str(cache.root),
                },
            )
            print(f"Wrote radius result to {args.output}")
        if result.status in ("invalid_nominal_batch", "invalid_evaluation"):
            return 3
        return 0
    finally:
        if sim is not None and injector is not None:
            injector.clear_disturbances()
            sim.detach_disturbance(injector)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.mode == "evaluate":
            return _run_evaluate(args)
        return _run_radius(args)
    except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
