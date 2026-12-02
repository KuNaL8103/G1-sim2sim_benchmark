"""Deterministic lockstep episode evaluation under one disturbance axis.

The evaluator is deliberately ROS-free and wall-clock-free: it composes an
existing :class:`G1MujocoSim` with a validated ONNX policy runner, advances
whole 20 ms control intervals, and reports simulation-time metrics. It is the
directly reusable primitive for Task 8's seed ledger, statistical metrics,
result cache, and robustness-radius search.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, fields
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..sim import G1MujocoSim, G1SimState
from .config import DisturbanceConfig, load_disturbance_config
from .injector import DisturbanceInjector


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"episode seed must be an integer, got {seed!r}")
    value = int(seed)
    if value < 0:
        raise ValueError("episode seed must be non-negative")
    return value


def _policy_provenance(runner: Any) -> tuple[
    str, str, int | None, str | None, dict[str, Any]
]:
    external_contract = getattr(runner, "external_contract", None)
    provenance_record = getattr(runner, "provenance_record", None)
    if external_contract is not None and callable(provenance_record):
        record = dict(provenance_record())
        policy_id = str(record.get("policy_id", "external_reference"))
        policy_sha256 = record.get("policy_sha256")
        policy_seed = record.get("training_seed")
        return (
            policy_id,
            "external_reference",
            int(policy_seed) if policy_seed is not None else None,
            str(policy_sha256) if policy_sha256 else None,
            record,
        )

    sidecar = getattr(runner, "sidecar", None)
    if sidecar is None:
        return (
            "unknown",
            "unknown",
            None,
            None,
            {
                "engine_origin": "unknown",
                "source": "unknown",
                "is_calibrated": None,
                "is_reinforcement_learning_policy": None,
                "description": (
                    "policy metadata unavailable; training provenance not verified"
                ),
            },
        )
    policy_id = str(
        getattr(sidecar, "policy_id", "") or getattr(sidecar, "policy_name", "unknown")
    )
    variant_name = str(getattr(sidecar, "variant_name", "unknown"))
    policy_seed = getattr(sidecar, "seed", None)
    policy_sha256 = getattr(sidecar, "onnx_sha256", None) or None
    source = str(getattr(sidecar, "source", "unknown"))
    engine_origin = str(getattr(sidecar, "engine_origin", "unknown"))
    is_calibrated = source == "fast_calibrated"
    provenance = {
        "engine_origin": engine_origin,
        "source": source,
        "is_calibrated": is_calibrated,
        "is_reinforcement_learning_policy": False if is_calibrated else None,
        "description": (
            "deterministically calibrated controller represented as an MLP and "
            "exported to ONNX; not an independently reinforcement-learning-trained "
            "mjlab/Isaac Lab policy"
            if is_calibrated
            else "external policy artifact; training provenance not verified by "
            "this benchmark"
        ),
    }
    return (
        policy_id,
        variant_name,
        int(policy_seed) if policy_seed is not None else None,
        policy_sha256,
        provenance,
    )


def _state_is_finite(state: G1SimState) -> bool:
    arrays = (
        state.pelvis_pos,
        state.pelvis_quat_wxyz,
        state.base_lin_vel_body,
        state.base_ang_vel_body,
        state.base_lin_acc_body,
        state.projected_gravity,
        state.joint_pos,
        state.joint_vel,
        state.applied_torque,
        state.prev_action,
    )
    return all(np.all(np.isfinite(array)) for array in arrays)


def _rmse(values: Sequence[float], target: float) -> float | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean((array - float(target)) ** 2)))


def _trajectory_sha256(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(
            f"{name}:{array.dtype.str}:{array.shape}:".encode("utf-8")
        )
        digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(slots=True)
class EpisodeResult:
    """One deterministic lockstep episode result.

    ``survived`` is true only for a completed episode with no fall and no
    failure. An early-fall episode can have a low pre-fall RMSE; it is still a
    failed episode and must not be interpreted as a successful rollout.
    """

    policy_id: str
    variant_name: str
    policy_seed: int | None
    policy_sha256: str | None
    policy_provenance: dict[str, Any]
    episode_seed: int
    axis_name: str
    severity: float
    effective_severity: float
    effective_parameters: dict[str, Any]
    cmd_vel: tuple[float, float, float]
    duration_sec: float
    simulated_duration_sec: float
    survived: bool
    is_fallen: bool
    survival_time_sec: float
    num_control_steps: int
    vx_rmse: float | None
    vy_rmse: float | None
    wz_rmse: float | None
    mean_torque_norm: float | None
    termination_reason: str
    numerical_failure: bool
    failure_category: str | None
    error_message: str | None
    push_events: list[dict[str, Any]]
    requested_delay_ms: float | None
    effective_delay_ms: float | None
    effective_timestep: float | None
    effective_decimation: int | None
    trajectory_sha256: str | None
    disturbance_seed: int | None = None
    mean_vx: float | None = None
    mean_vy: float | None = None
    mean_wz: float | None = None
    trace: dict[str, np.ndarray] | None = field(default=None, repr=False)
    adapter_metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible result without the optional raw trace."""
        payload = {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if item.name != "trace"
        }
        return _json_safe(payload)


def run_disturbed_episode(
    sim: G1MujocoSim,
    runner: Any,
    axis_name: str,
    severity: float,
    cmd_vel: ArrayLike,
    duration_sec: float = 4.0,
    seed: int = 0,
    config: DisturbanceConfig | None = None,
    *,
    initial_qpos_override: NDArray[np.float64] | None = None,
    initial_qvel_override: NDArray[np.float64] | None = None,
    disturbance_seed: int | None = None,
    capture_trace: bool = False,
) -> EpisodeResult:
    """Run one deterministic disturbed episode and return its metrics.

    Sampling convention: the body-frame pelvis velocity read at the **end** of
    each 20 ms control interval is compared with the command held during that
    interval. Velocity RMSE uses ground-truth simulator state, never the noisy
    policy observation. Forward, lateral, and yaw errors remain separate.

    ``initial_qpos_override`` / ``initial_qvel_override`` are fixture hooks for
    deterministic forced-fall tests. Normal evaluation uses the MJCF ``home``
    keyframe.
    """
    command = np.asarray(cmd_vel, dtype=np.float64).reshape(-1)
    if command.shape != (3,):
        raise ValueError(f"cmd_vel must have shape (3,), got {command.shape}")
    if not np.all(np.isfinite(command)):
        raise ValueError("cmd_vel contains non-finite values")

    try:
        duration = float(duration_sec)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"duration_sec must be numeric, got {duration_sec!r}"
        ) from exc
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_sec must be finite and positive")

    resolved_seed = _validate_seed(seed)
    resolved_disturbance_seed = (
        resolved_seed
        if disturbance_seed is None
        else _validate_seed(disturbance_seed)
    )
    injector = sim.disturbance_injector
    created_injector = False
    if injector is None:
        resolved_config = config if config is not None else load_disturbance_config()
        try:
            resolved_config.axis(axis_name).validate_severity(severity)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        injector = DisturbanceInjector(sim, resolved_config)
        created_injector = True
    else:
        try:
            injector.config.axis(axis_name).validate_severity(severity)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc

    control_dt = float(sim.contract.physics_dt) * int(sim.contract.decimation)
    max_steps = max(1, int(math.ceil(duration / control_dt - 1e-9)))

    (
        policy_id,
        variant_name,
        policy_seed,
        policy_sha256,
        provenance,
    ) = _policy_provenance(runner)

    recorded: dict[str, list[np.ndarray] | list[float]] = {
        "clean_obs": [],
        "noisy_obs": [],
        "action": [],
        "qpos_post": [],
        "qvel_post": [],
        "torque": [],
        "noise_draws": [],
        "vx": [],
        "vy": [],
        "wz": [],
    }
    num_steps = 0
    termination_reason = "completed"
    numerical_failure = False
    failure_category: str | None = None
    error_message: str | None = None
    is_fallen = False
    survived = False
    survival_time = 0.0
    simulated_duration = 0.0
    active_telemetry: dict[str, Any] = {}
    push_events: list[dict[str, Any]] = []

    try:
        # Restore nominal model parameters first, then reset the episode and
        # arm the requested axis from an exact nominal snapshot.
        injector.clear_disturbances()
        initial_state = sim.reset(
            seed=resolved_seed,
            qpos_override=initial_qpos_override,
            qvel_override=initial_qvel_override,
        )
        injector.reset(seed=resolved_disturbance_seed)
        injector.apply(axis_name, severity, resolved_disturbance_seed)

        # Every real episode starts from a clean policy runner. A cached
        # episode is a reused result, not an inference-state replay, so this
        # reset is unconditional for runners that expose episode state.
        reset_runner = getattr(runner, "reset_episode", None)
        if not initial_state.is_fallen and callable(reset_runner):
            try:
                reset_runner()
            except Exception as exc:
                termination_reason = "inference_error"
                failure_category = "inference"
                error_message = f"policy reset failed: {exc}"
                max_steps = 0

        is_fallen = bool(initial_state.is_fallen)
        survival_time = float(initial_state.sim_time)
        simulated_duration = float(initial_state.sim_time)

        if is_fallen:
            termination_reason = "fall"
            failure_category = "fall"
        else:
            for _ in range(max_steps):
                try:
                    state_before = sim.get_raw_state()
                    clean_obs = sim.get_observation(command)
                    noisy_obs = injector.transform_observation(clean_obs)
                except Exception as exc:
                    termination_reason = "numerical_failure"
                    numerical_failure = True
                    failure_category = "numerical"
                    error_message = f"observation assembly failed: {exc}"
                    break

                try:
                    if (
                        getattr(runner, "requires_step_context", False)
                        and hasattr(runner, "predict_from_context")
                    ):
                        # External policies may require raw physical state that
                        # is not in the 78-D canonical observation. The context
                        # carries both the noisy canonical vector (authoritative
                        # for shared sensor terms) and clean raw state (for
                        # additional terms such as base linear velocity).
                        from ..inference.context import PolicyStepContext

                        context = PolicyStepContext.from_sim_state(
                            state_before,
                            cmd_vel=command,
                            canonical_observation=noisy_obs,
                            clean_canonical_observation=clean_obs,
                            noise_active=bool(
                                injector.active_axis == "obs_noise_scale"
                                and not injector.is_noop
                            ),
                        )
                        action = runner.predict_from_context(context)
                    else:
                        action = runner.predict(noisy_obs)
                except Exception as exc:
                    termination_reason = "inference_error"
                    failure_category = "inference"
                    error_message = f"policy inference failed: {exc}"
                    break

                action_array = np.asarray(action, dtype=np.float32).reshape(-1)
                if action_array.shape != (sim.contract.num_joints,):
                    termination_reason = "numerical_failure"
                    numerical_failure = True
                    failure_category = "numerical"
                    error_message = (
                        "policy action has shape "
                        f"{action_array.shape}, expected "
                        f"({sim.contract.num_joints},)"
                    )
                    break
                if not np.all(np.isfinite(action_array)):
                    termination_reason = "numerical_failure"
                    numerical_failure = True
                    failure_category = "numerical"
                    error_message = "policy action contains non-finite values"
                    break

                try:
                    state = sim.step(action_array)
                except Exception as exc:
                    termination_reason = "simulation_error"
                    failure_category = "simulation"
                    error_message = f"simulator step failed: {exc}"
                    break

                if not _state_is_finite(state):
                    termination_reason = "numerical_failure"
                    numerical_failure = True
                    failure_category = "numerical"
                    error_message = "simulator state contains non-finite values"
                    break

                num_steps += 1
                recorded["clean_obs"].append(clean_obs.copy())
                recorded["noisy_obs"].append(
                    np.asarray(noisy_obs, dtype=np.float32).copy()
                )
                recorded["action"].append(action_array.copy())
                recorded["qpos_post"].append(sim.data.qpos.copy())
                recorded["qvel_post"].append(sim.data.qvel.copy())
                recorded["torque"].append(
                    np.asarray(state.applied_torque, dtype=np.float32).copy()
                )
                noise_draw = injector.last_observation_noise_draw
                recorded["noise_draws"].append(
                    np.zeros(sim.contract.obs_dim, dtype=np.float32)
                    if noise_draw is None
                    else noise_draw
                )
                recorded["vx"].append(float(state.base_lin_vel_body[0]))
                recorded["vy"].append(float(state.base_lin_vel_body[1]))
                recorded["wz"].append(float(state.base_ang_vel_body[2]))

                survival_time = float(state.sim_time)
                simulated_duration = float(state.sim_time)
                if state.is_fallen:
                    is_fallen = True
                    termination_reason = "fall"
                    failure_category = "fall"
                    break

            if termination_reason == "completed":
                survived = True

        active_telemetry = injector.get_active_disturbance()
        push_events = injector.push_events
    finally:
        injector.clear_disturbances()
        if created_injector:
            sim.detach_disturbance(injector)

    # Trajectory hash is computed from every recorded per-step array so two
    # nominally identical episodes can be compared bit-for-bit.
    trajectory_sha256: str | None = None
    trace: dict[str, np.ndarray] | None = None
    if num_steps > 0:
        arrays: dict[str, np.ndarray] = {}
        for name, values in recorded.items():
            if name in ("vx", "vy", "wz"):
                arrays[name] = np.asarray(values, dtype=np.float64)
            elif name in (
                "clean_obs",
                "noisy_obs",
                "action",
                "torque",
                "noise_draws",
            ):
                arrays[name] = np.asarray(values, dtype=np.float32)
            else:
                arrays[name] = np.asarray(values, dtype=np.float64)
        trajectory_sha256 = _trajectory_sha256(arrays)
        if capture_trace:
            trace = {name: array.copy() for name, array in arrays.items()}

    vx_values = [float(value) for value in recorded["vx"]]
    vy_values = [float(value) for value in recorded["vy"]]
    wz_values = [float(value) for value in recorded["wz"]]
    torque_values = [np.asarray(value, dtype=np.float64) for value in recorded["torque"]]

    adapter_metadata: dict[str, Any] | None = None
    if (
        getattr(runner, "external_contract", None) is not None
        and hasattr(runner, "get_policy_metadata")
    ):
        try:
            adapter_metadata = dict(runner.get_policy_metadata())
        except Exception as exc:  # metadata must not invalidate a physical run
            adapter_metadata = {
                "adapter_metadata_error": f"{type(exc).__name__}: {exc}"
            }

    return EpisodeResult(
        policy_id=policy_id,
        variant_name=variant_name,
        policy_seed=policy_seed,
        policy_sha256=policy_sha256,
        policy_provenance=provenance,
        episode_seed=resolved_seed,
        axis_name=str(axis_name),
        severity=float(active_telemetry.get("severity", severity)),
        effective_severity=float(
            active_telemetry.get("effective_severity", severity)
        ),
        effective_parameters=dict(
            active_telemetry.get("effective_parameters", {})
        ),
        cmd_vel=(float(command[0]), float(command[1]), float(command[2])),
        duration_sec=duration,
        simulated_duration_sec=float(simulated_duration),
        survived=bool(survived and not is_fallen and not numerical_failure),
        is_fallen=bool(is_fallen),
        survival_time_sec=float(survival_time),
        num_control_steps=int(num_steps),
        vx_rmse=_rmse(vx_values, command[0]),
        vy_rmse=_rmse(vy_values, command[1]),
        wz_rmse=_rmse(wz_values, command[2]),
        mean_torque_norm=(
            float(np.mean([np.linalg.norm(value) for value in torque_values]))
            if torque_values
            else None
        ),
        termination_reason=termination_reason,
        numerical_failure=bool(numerical_failure),
        failure_category=failure_category,
        error_message=error_message,
        push_events=push_events,
        requested_delay_ms=float(active_telemetry.get("requested_delay_ms", 0.0)),
        effective_delay_ms=float(active_telemetry.get("effective_delay_ms", 0.0)),
        effective_timestep=float(
            active_telemetry.get("effective_timestep", sim.contract.physics_dt)
        ),
        effective_decimation=int(
            active_telemetry.get(
                "effective_decimation", int(sim.contract.decimation)
            )
        ),
        trajectory_sha256=trajectory_sha256,
        disturbance_seed=resolved_disturbance_seed,
        mean_vx=(float(np.mean(vx_values)) if vx_values else None),
        mean_vy=(float(np.mean(vy_values)) if vy_values else None),
        mean_wz=(float(np.mean(wz_values)) if wz_values else None),
        trace=trace,
        adapter_metadata=adapter_metadata,
    )
