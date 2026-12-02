"""CLI smoke evaluation for the seven-axis lockstep disturbance suite.

A physical fall is a legitimate experimental result and does not change the
exit code. Invalid configuration, missing artifacts, and numerical/inference
infrastructure failures return a nonzero exit code.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from ..inference import OnnxPolicyRunner
from ..sim import G1MujocoSim
from .config import CANONICAL_AXES, DisturbanceConfig, load_disturbance_config
from .episode import EpisodeResult, run_disturbed_episode
from .injector import DisturbanceInjector


def _artifacts_dir() -> Path:
    override = os.environ.get("G1_ARTIFACTS_DIR")
    if override:
        return Path(override).expanduser()
    cwd = Path.cwd()
    for parent in (cwd, *cwd.parents):
        candidate = parent / "artifacts" / "policies"
        if candidate.is_dir():
            return candidate
    return cwd / "artifacts" / "policies"


def resolve_onnx_path(
    policy_variant: str,
    policy_seed: int,
    onnx_path: str | Path | None = None,
) -> Path:
    if onnx_path is not None and str(onnx_path):
        candidate = Path(onnx_path).expanduser()
    else:
        candidate = (
            _artifacts_dir() / f"{policy_variant}_seed{int(policy_seed)}.onnx"
        )
    resolved = candidate.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"ONNX policy not found: {resolved}")
    return resolved


def _all_axes_cases(
    config: DisturbanceConfig,
) -> list[tuple[str, float]]:
    cases: list[tuple[str, float]] = []
    for axis_name in CANONICAL_AXES:
        spec = config.axis(axis_name)
        low = float(spec.severity_min)
        high = float(spec.severity_max)
        cases.append((axis_name, low))
        cases.append((axis_name, 0.5 * high))
        cases.append((axis_name, high))
    return cases


def _format_optional(value: float | None, precision: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{precision}f}"


def _print_table(results: Sequence[EpisodeResult]) -> None:
    print(
        f"{'Policy':24s} {'Axis':20s} {'Severity':>9s} {'Survived':>8s} "
        f"{'Survival':>9s} {'vx RMSE':>9s} {'vy RMSE':>9s} {'wz RMSE':>9s}"
    )
    for result in results:
        print(
            f"{result.variant_name:24s} "
            f"{result.axis_name:20s} "
            f"{result.severity:9.3f} "
            f"{'yes' if result.survived else 'no':>8s} "
            f"{result.survival_time_sec:8.3f}s "
            f"{_format_optional(result.vx_rmse):>9s} "
            f"{_format_optional(result.vy_rmse):>9s} "
            f"{_format_optional(result.wz_rmse):>9s}"
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run deterministic lockstep Sim2Sim episodes under the seven "
            "evaluation disturbance axes."
        )
    )
    parser.add_argument("--policy-variant", default="full_dr")
    parser.add_argument("--policy-seed", type=int, default=101)
    parser.add_argument("--episode-seed", type=int, default=42)
    parser.add_argument("--axis", choices=CANONICAL_AXES, default=None)
    parser.add_argument("--severity", type=float, default=None)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--vx", type=float, default=0.3)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--wz", type=float, default=0.0)
    parser.add_argument(
        "--all-axes",
        action="store_true",
        help=(
            "evaluate nominal, half-range, and upper-bound severity for every "
            "axis with one fixed command and seed"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="optional path for a structured JSON result file",
    )
    parser.add_argument("--onnx-path", default="")
    parser.add_argument("--config", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.duration <= 0.0 or not np.isfinite(args.duration):
        parser.error("--duration must be finite and positive")
    if not all(np.isfinite(value) for value in (args.vx, args.vy, args.wz)):
        parser.error("--vx/--vy/--wz must be finite")
    if args.all_axes and (args.axis is not None or args.severity is not None):
        parser.error("--all-axes cannot be combined with --axis or --severity")
    if not args.all_axes:
        if args.axis is None:
            parser.error("--axis is required unless --all-axes is set")
        if args.severity is None:
            parser.error("--severity is required unless --all-axes is set")

    try:
        config = load_disturbance_config(args.config or None)
        if args.all_axes:
            cases = _all_axes_cases(config)
        else:
            assert args.axis is not None and args.severity is not None
            # Validate before touching any simulator state.
            config.axis(args.axis).validate_severity(args.severity)
            cases = [(args.axis, float(args.severity))]
        onnx_path = resolve_onnx_path(
            args.policy_variant,
            args.policy_seed,
            args.onnx_path or None,
        )
        runner = OnnxPolicyRunner(onnx_path)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    command = np.array([args.vx, args.vy, args.wz], dtype=np.float64)
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, config)
    results: list[EpisodeResult] = []
    infrastructure_failure = False

    try:
        for axis_name, severity in cases:
            result = run_disturbed_episode(
                sim,
                runner,
                axis_name,
                severity,
                command,
                duration_sec=args.duration,
                seed=args.episode_seed,
                config=config,
            )
            results.append(result)
            if result.termination_reason in (
                "numerical_failure",
                "inference_error",
                "simulation_error",
            ):
                infrastructure_failure = True
    finally:
        injector.clear_disturbances()
        sim.detach_disturbance(injector)

    if results:
        provenance = results[0].policy_provenance
        print(
            "Policy provenance: "
            f"variant={results[0].variant_name} "
            f"source={provenance.get('source')} "
            f"calibrated={provenance.get('is_calibrated')} "
            f"RL-trained={provenance.get('is_reinforcement_learning_policy')}"
        )
        print(
            "Note: "
            f"{provenance.get('description')}"
        )
        print()
    _print_table(results)

    failures = [
        result
        for result in results
        if result.termination_reason
        in ("numerical_failure", "inference_error", "simulation_error")
    ]
    if failures:
        print()
        print("Infrastructure/numerical failures:")
        for result in failures:
            print(
                f"  {result.variant_name} {result.axis_name} "
                f"severity={result.severity}: {result.termination_reason} "
                f"({result.error_message})"
            )

    if args.output is not None:
        output_path = Path(args.output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "policy_variant": args.policy_variant,
            "policy_seed": int(args.policy_seed),
            "episode_seed": int(args.episode_seed),
            "cmd_vel": [float(value) for value in command],
            "duration_sec": float(args.duration),
            "all_axes": bool(args.all_axes),
            "policy_provenance": (
                results[0].policy_provenance if results else None
            ),
            "episodes": [result.to_dict() for result in results],
        }
        output_path.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote {len(results)} episode results to {output_path}")

    return 3 if infrastructure_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
