"""Golden-trace recording and deterministic Sim2Sim parity verification."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import mujoco
import numpy as np
import torch

from ..contract import load_contract
from ..inference import OnnxPolicyRunner
from ..sim import G1MujocoSim
from ..train.dr_config import DEFAULT_VARIANT_NAMES, load_named_variant
from ..train.mjlab_wrapper import (
    MjlabEnvironmentBridge,
    load_policy_checkpoint,
    train_or_generate_family,
)

ArrayTransform = Callable[[np.ndarray], np.ndarray]

_REQUIRED_TRACE_KEYS = (
    "qpos_pre",
    "qvel_pre",
    "prev_action_pre",
    "cmd_vel",
    "obs",
    "action",
    "applied_torque",
    "pelvis_quat_wxyz",
    "qpos_post",
    "qvel_post",
)


def default_cmd_vel_schedule(num_steps: int = 100) -> np.ndarray:
    """Return the deterministic 3-axis command schedule used for golden traces."""
    schedule = np.zeros((max(0, int(num_steps)), 3), dtype=np.float32)
    if num_steps <= 0:
        return schedule
    schedule[: min(35, num_steps)] = np.array([0.35, 0.0, 0.0], dtype=np.float32)
    if num_steps > 35:
        schedule[35 : min(70, num_steps)] = np.array(
            [0.30, 0.15, 0.30], dtype=np.float32
        )
    if num_steps > 70:
        schedule[70:] = np.array([0.0, -0.10, -0.25], dtype=np.float32)
    return schedule


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _contract_sha256() -> str:
    contract = load_contract()
    canonical = json.dumps(
        contract.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def record_mjlab_golden_trace(
    pt_checkpoint_path: Path,
    output_npz_path: Path | None = None,
    cmd_vel_schedule: np.ndarray | None = None,
    num_steps: int = 100,
    seed: int = 101,
) -> dict[str, np.ndarray]:
    """Record a deterministic PyTorch policy trace on nominal MuJoCo physics."""
    checkpoint_path = Path(pt_checkpoint_path)
    normalizer, actor, checkpoint = load_policy_checkpoint(checkpoint_path)
    normalizer.eval()
    actor.eval()

    if cmd_vel_schedule is None:
        schedule = default_cmd_vel_schedule(num_steps)
    else:
        schedule = np.asarray(cmd_vel_schedule, dtype=np.float32)
        if schedule.shape != (num_steps, 3):
            raise ValueError(
                f"cmd_vel_schedule must have shape ({num_steps}, 3), "
                f"got {schedule.shape}"
            )
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")

    nominal = load_named_variant("baseline_none")
    bridge = MjlabEnvironmentBridge(nominal, variant_name="baseline_none", seed=seed)
    bridge.reset(seed=seed)

    arrays: dict[str, np.ndarray] = {
        "qpos_pre": np.zeros((num_steps, bridge.sim.model.nq), dtype=np.float64),
        "qvel_pre": np.zeros((num_steps, bridge.sim.model.nv), dtype=np.float64),
        "prev_action_pre": np.zeros((num_steps, 23), dtype=np.float32),
        "cmd_vel": np.asarray(schedule, dtype=np.float32).copy(),
        "obs": np.zeros((num_steps, 78), dtype=np.float32),
        "action": np.zeros((num_steps, 23), dtype=np.float32),
        "applied_torque": np.zeros((num_steps, 23), dtype=np.float32),
        "pelvis_quat_wxyz": np.zeros((num_steps, 4), dtype=np.float64),
        "qpos_post": np.zeros((num_steps, bridge.sim.model.nq), dtype=np.float64),
        "qvel_post": np.zeros((num_steps, bridge.sim.model.nv), dtype=np.float64),
        "is_fallen": np.zeros(num_steps, dtype=bool),
    }

    for step in range(num_steps):
        pre_state = bridge.sim.get_raw_state()
        arrays["qpos_pre"][step] = bridge.sim.data.qpos
        arrays["qvel_pre"][step] = bridge.sim.data.qvel
        arrays["prev_action_pre"][step] = bridge.sim.prev_action
        arrays["pelvis_quat_wxyz"][step] = pre_state.pelvis_quat_wxyz

        observation = bridge.get_observation(schedule[step])
        with torch.no_grad():
            action = actor(normalizer(torch.from_numpy(observation[None, :]))).numpy()[
                0
            ]
        action = np.asarray(action, dtype=np.float32)

        arrays["obs"][step] = observation
        arrays["action"][step] = action
        state = bridge.step(action)
        arrays["applied_torque"][step] = np.asarray(
            state.applied_torque, dtype=np.float32
        )
        arrays["qpos_post"][step] = bridge.sim.data.qpos
        arrays["qvel_post"][step] = bridge.sim.data.qvel
        arrays["is_fallen"][step] = state.is_fallen

    if output_npz_path is not None:
        output_path = Path(output_npz_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path, **arrays)
        metadata = {
            "variant_name": str(checkpoint.get("variant_name", "custom")),
            "seed": int(seed),
            "num_steps": int(num_steps),
            "trace_sha256": _sha256_file(output_path),
            "contract_sha256": _contract_sha256(),
        }
        metadata_path = Path(str(output_path) + ".json")
        metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

    return arrays


@dataclass(slots=True)
class ParityReport:
    passed: bool
    num_steps: int
    atol: float
    max_teacher_obs_err: float
    max_teacher_action_err: float
    max_rollout_obs_err: float
    max_rollout_action_err: float
    max_rollout_qpos_err: float
    max_rollout_torque_err: float
    failure_reason: str | None = None


def _load_trace(
    trace_data_or_path: Path | dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    if isinstance(trace_data_or_path, (str, Path)):
        with np.load(Path(trace_data_or_path), allow_pickle=False) as archive:
            trace = {key: archive[key] for key in archive.files}
    else:
        trace = {key: np.asarray(value) for key, value in trace_data_or_path.items()}
    missing = [key for key in _REQUIRED_TRACE_KEYS if key not in trace]
    if missing:
        raise ValueError(f"golden trace is missing arrays: {missing}")
    return trace


def verify_sim2sim_parity(
    onnx_path: Path,
    trace_data_or_path: Path | dict[str, np.ndarray],
    atol: float = 1e-5,
    obs_transform: ArrayTransform | None = None,
    action_transform: ArrayTransform | None = None,
    decimation_override: int | None = None,
) -> ParityReport:
    """Verify teacher-forced and closed-loop MuJoCo/ONNX parity."""
    if atol <= 0.0:
        raise ValueError("atol must be positive")

    trace = _load_trace(trace_data_or_path)
    num_steps = int(trace["cmd_vel"].shape[0])
    if num_steps <= 0:
        raise ValueError("golden trace must contain at least one step")
    if trace["obs"].shape != (num_steps, 78):
        raise ValueError("trace obs must have shape (num_steps, 78)")
    if trace["action"].shape != (num_steps, 23):
        raise ValueError("trace action must have shape (num_steps, 23)")
    for key in ("qpos_pre", "qpos_post"):
        if trace[key].shape[0] != num_steps:
            raise ValueError(f"trace {key} has inconsistent length")
    for key in ("qvel_pre", "qvel_post"):
        if trace[key].shape[0] != num_steps:
            raise ValueError(f"trace {key} has inconsistent length")

    sim = G1MujocoSim()
    if decimation_override is not None:
        override = int(decimation_override)
        if override <= 0:
            raise ValueError("decimation_override must be positive")
        sim.contract = sim.contract.model_copy(update={"decimation": override})
    runner = OnnxPolicyRunner(Path(onnx_path))

    max_teacher_obs_err = 0.0
    max_teacher_action_err = 0.0
    for step in range(num_steps):
        sim.data.qpos[:] = trace["qpos_pre"][step]
        sim.data.qvel[:] = trace["qvel_pre"][step]
        sim.prev_action = np.asarray(
            trace["prev_action_pre"][step], dtype=np.float32
        ).copy()
        mujoco.mj_forward(sim.model, sim.data)

        observation = sim.get_observation(trace["cmd_vel"][step])
        if obs_transform is not None:
            observation = np.asarray(obs_transform(observation), dtype=np.float32)
        action = runner.predict(observation)
        if action_transform is not None:
            action = np.asarray(action_transform(action), dtype=np.float32)

        max_teacher_obs_err = max(
            max_teacher_obs_err,
            float(np.max(np.abs(observation - trace["obs"][step]))),
        )
        max_teacher_action_err = max(
            max_teacher_action_err,
            float(np.max(np.abs(action - trace["action"][step]))),
        )

    sim.reset(
        qpos_override=trace["qpos_pre"][0],
        qvel_override=trace["qvel_pre"][0],
    )
    sim.prev_action = np.asarray(trace["prev_action_pre"][0], dtype=np.float32).copy()

    max_rollout_obs_err = 0.0
    max_rollout_action_err = 0.0
    max_rollout_qpos_err = 0.0
    max_rollout_torque_err = 0.0
    for step in range(num_steps):
        observation = sim.get_observation(trace["cmd_vel"][step])
        if obs_transform is not None:
            observation = np.asarray(obs_transform(observation), dtype=np.float32)
        action = runner.predict(observation)
        if action_transform is not None:
            action = np.asarray(action_transform(action), dtype=np.float32)

        max_rollout_obs_err = max(
            max_rollout_obs_err,
            float(np.max(np.abs(observation - trace["obs"][step]))),
        )
        max_rollout_action_err = max(
            max_rollout_action_err,
            float(np.max(np.abs(action - trace["action"][step]))),
        )
        state = sim.step(action)
        max_rollout_qpos_err = max(
            max_rollout_qpos_err,
            float(np.max(np.abs(sim.data.qpos - trace["qpos_post"][step]))),
        )
        max_rollout_torque_err = max(
            max_rollout_torque_err,
            float(
                np.max(
                    np.abs(
                        np.asarray(state.applied_torque, dtype=np.float32)
                        - trace["applied_torque"][step]
                    )
                )
            ),
        )

    failures: list[str] = []
    if max_teacher_obs_err >= atol:
        failures.append(f"teacher obs err {max_teacher_obs_err:.3e} >= atol {atol:.1e}")
    if max_teacher_action_err >= atol:
        failures.append(
            f"teacher action err {max_teacher_action_err:.3e} >= atol {atol:.1e}"
        )
    if max_rollout_obs_err >= atol:
        failures.append(f"rollout obs err {max_rollout_obs_err:.3e} >= atol {atol:.1e}")
    if max_rollout_action_err >= atol:
        failures.append(
            f"rollout action err {max_rollout_action_err:.3e} >= atol {atol:.1e}"
        )

    return ParityReport(
        passed=not failures,
        num_steps=num_steps,
        atol=float(atol),
        max_teacher_obs_err=max_teacher_obs_err,
        max_teacher_action_err=max_teacher_action_err,
        max_rollout_obs_err=max_rollout_obs_err,
        max_rollout_action_err=max_rollout_action_err,
        max_rollout_qpos_err=max_rollout_qpos_err,
        max_rollout_torque_err=max_rollout_torque_err,
        failure_reason="; ".join(failures) if failures else None,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate golden traces and verify MuJoCo/ONNX parity."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("results/cache/policies"),
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=Path("artifacts/policies"),
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=Path("artifacts/golden_traces"),
    )
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--variants", nargs="+", default=None)
    args = parser.parse_args(argv)

    variants = list(DEFAULT_VARIANT_NAMES) if args.variants is None else args.variants
    checkpoint_dir = Path(args.checkpoint_dir)
    onnx_dir = Path(args.onnx_dir)
    trace_dir = Path(args.trace_dir)

    missing_variants = [
        variant
        for variant in variants
        if not (checkpoint_dir / f"{variant}_seed{int(args.seed)}.pt").is_file()
    ]
    if missing_variants:
        train_or_generate_family(
            checkpoint_dir,
            seeds=[int(args.seed)],
            variants=missing_variants,
        )

    rows: list[tuple[str, ParityReport]] = []
    all_passed = True
    for variant in variants:
        pt_path = checkpoint_dir / f"{variant}_seed{int(args.seed)}.pt"
        onnx_path = onnx_dir / f"{variant}_seed{int(args.seed)}.onnx"
        trace_path = trace_dir / f"{variant}_seed{int(args.seed)}_trace.npz"
        record_mjlab_golden_trace(
            pt_path,
            trace_path,
            num_steps=100,
            seed=int(args.seed),
        )
        report = verify_sim2sim_parity(onnx_path, trace_path, atol=float(args.atol))
        rows.append((variant, report))
        all_passed = all_passed and report.passed

    print(
        f"{'variant':24s} {'teacher_obs':>11s} {'teacher_act':>11s} "
        f"{'rollout_obs':>11s} {'rollout_act':>11s} {'result':>7s}"
    )
    for variant, report in rows:
        print(
            f"{variant:24s} "
            f"{report.max_teacher_obs_err:11.3e} "
            f"{report.max_teacher_action_err:11.3e} "
            f"{report.max_rollout_obs_err:11.3e} "
            f"{report.max_rollout_action_err:11.3e} "
            f"{'PASS' if report.passed else 'FAIL':>7s}"
        )
        if not report.passed and report.failure_reason:
            print(f"  {report.failure_reason}")

    print(f"Parity tolerance: {args.atol:.1e}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
