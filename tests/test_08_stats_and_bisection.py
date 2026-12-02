"""Task 8 statistical engine, seed ledger, cache, and bisection tests."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts" / "policies"
GOLDEN = REPO_ROOT / "artifacts" / "golden_traces"

try:
    from g1_sim2sim.benchmark import (
        BatchMetrics,
        BisectionResult,
        CacheIdentityContext,
        CommandBounds,
        EvaluationProtocol,
        ResultCache,
        ScenarioProfile,
        SearchConfig,
        SeedLedger,
        TrackingThresholds,
        benchmark_preset_names,
        canonical_sha256,
        compute_batch_metrics,
        derive_seed,
        evaluate_acceptance,
        evaluate_policy_batch,
        find_robustness_radius,
        load_benchmark_config,
        required_zero_fall_trials,
        wilson_score_interval,
    )
    from g1_sim2sim.benchmark.cache import (
        batch_cache_config,
        episode_cache_config,
        search_cache_config,
    )
    from g1_sim2sim.benchmark.cli import main as benchmark_cli_main
    from g1_sim2sim.contract import load_contract
    from g1_sim2sim.disturbances.config import load_disturbance_config
    from g1_sim2sim.disturbances.episode import EpisodeResult, run_disturbed_episode
    from g1_sim2sim.disturbances.injector import DisturbanceInjector
    from g1_sim2sim.disturbances.noise import ObservationNoiseModel
    from g1_sim2sim.inference import OnnxPolicyRunner
    from g1_sim2sim.sim import G1MujocoSim
except ModuleNotFoundError:
    sys.path.insert(0, str(REPO_ROOT / "src" / "g1_sim2sim"))
    from g1_sim2sim.benchmark import (
        BatchMetrics,
        BisectionResult,
        CacheIdentityContext,
        CommandBounds,
        EvaluationProtocol,
        ResultCache,
        ScenarioProfile,
        SearchConfig,
        SeedLedger,
        TrackingThresholds,
        benchmark_preset_names,
        canonical_sha256,
        compute_batch_metrics,
        derive_seed,
        evaluate_acceptance,
        evaluate_policy_batch,
        find_robustness_radius,
        load_benchmark_config,
        required_zero_fall_trials,
        wilson_score_interval,
    )
    from g1_sim2sim.benchmark.cache import (
        batch_cache_config,
        episode_cache_config,
        search_cache_config,
    )
    from g1_sim2sim.benchmark.cli import main as benchmark_cli_main
    from g1_sim2sim.contract import load_contract
    from g1_sim2sim.disturbances.config import load_disturbance_config
    from g1_sim2sim.disturbances.episode import EpisodeResult, run_disturbed_episode
    from g1_sim2sim.disturbances.injector import DisturbanceInjector
    from g1_sim2sim.disturbances.noise import ObservationNoiseModel
    from g1_sim2sim.inference import OnnxPolicyRunner
    from g1_sim2sim.sim import G1MujocoSim


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifact_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(ARTIFACTS.glob("*")):
        if path.is_file() and (
            path.suffix == ".onnx" or path.name.endswith(".meta.json")
        ):
            hashes[path.name] = _sha256(path)
    for path in sorted(GOLDEN.glob("*")):
        if path.is_file():
            hashes[str(path)] = _sha256(path)
    return hashes


def _protocol(
    preset: str = "smoke",
    *,
    axis_name: str | None = None,
    severity: float = 0.0,
    **overrides,
):
    config = load_benchmark_config(preset)
    disturbance = config.disturbance_config()
    updates = {
        "axis_name": axis_name or config.protocol.axis_name,
        "severity": float(severity),
    }
    updates.update(overrides)
    protocol = config.protocol.with_overrides(**updates)
    protocol.validate_against(disturbance)
    return protocol, disturbance, disturbance.axis(protocol.axis_name)


def _synthetic_episode(
    index: int,
    *,
    reason: str = "completed",
    axis_name: str = "push_impulse_mps",
    severity: float = 0.0,
    effective_severity: float | None = None,
    cmd_vel: tuple[float, float, float] = (0.3, 0.0, 0.0),
    duration: float = 4.0,
    vx_rmse: float = 0.2,
    vy_rmse: float = 0.0,
    wz_rmse: float = 0.0,
    survival: float | None = None,
    trajectory_sha256: str | None = None,
    push_events: list[dict] | None = None,
    policy_id: str = "synthetic",
    variant_name: str = "test",
    provenance: dict | None = None,
    episode_seed: int | None = None,
    disturbance_seed: int | None = None,
    effective_parameters: dict | None = None,
) -> EpisodeResult:
    if survival is None:
        survival = duration if reason == "completed" else 1.0
    simulated = survival
    failure_category = (
        None
        if reason in ("completed", "fall")
        else {
            "numerical_failure": "numerical",
            "inference_error": "inference",
            "simulation_error": "simulation",
        }.get(reason, "unknown")
    )
    return EpisodeResult(
        policy_id=policy_id,
        variant_name=variant_name,
        policy_seed=101,
        policy_sha256="a" * 64,
        policy_provenance=provenance
        or {
            "engine_origin": "mjlab_mujoco",
            "source": "fast_calibrated",
            "is_calibrated": True,
            "is_reinforcement_learning_policy": False,
        },
        episode_seed=index if episode_seed is None else int(episode_seed),
        axis_name=axis_name,
        severity=float(severity),
        effective_severity=(
            float(severity)
            if effective_severity is None
            else float(effective_severity)
        ),
        effective_parameters=(
            effective_parameters
            if effective_parameters is not None
            else {"severity": float(severity)}
        ),
        cmd_vel=cmd_vel,
        duration_sec=float(duration),
        simulated_duration_sec=float(simulated),
        survived=reason == "completed",
        is_fallen=reason == "fall",
        survival_time_sec=float(survival),
        num_control_steps=int(round(simulated / 0.02)),
        vx_rmse=vx_rmse,
        vy_rmse=vy_rmse,
        wz_rmse=wz_rmse,
        mean_torque_norm=1.0,
        termination_reason=reason,
        numerical_failure=reason == "numerical_failure",
        failure_category=failure_category,
        error_message=(
            None
            if reason in ("completed", "fall")
            else f"synthetic {reason}"
        ),
        push_events=push_events or [],
        requested_delay_ms=0.0,
        effective_delay_ms=0.0,
        effective_timestep=0.001,
        effective_decimation=20,
        trajectory_sha256=(
            trajectory_sha256
            if trajectory_sha256 is not None
            else f"{index:064x}"
        ),
        disturbance_seed=index if disturbance_seed is None else disturbance_seed,
        mean_vx=0.01,
        mean_vy=0.0,
        mean_wz=0.0,
    )


def _context(
    *,
    policy_sha: str = "a" * 64,
    sidecar_sha: str = "b" * 64,
    contract_sha: str = "c" * 64,
    model_fingerprint: str = "d" * 64,
    disturbance_sha: str = "e" * 64,
    evaluator_fingerprint: str = "f" * 64,
) -> CacheIdentityContext:
    return CacheIdentityContext(
        policy_id="synthetic",
        policy_onnx_sha256=policy_sha,
        policy_sidecar_sha256=sidecar_sha,
        contract_sha256=contract_sha,
        model_fingerprint=model_fingerprint,
        disturbance_config_sha256=disturbance_sha,
        evaluator_fingerprint=evaluator_fingerprint,
        mujoco_version="4.0.1",
        onnxruntime_version="1.31.1",
        numpy_version="1.26.4",
        inference_settings={"intra_op_num_threads": 1},
    )


def _synthetic_runner(
    predicate,
    *,
    vx_rmse: float = 0.2,
    reason_override: str | None = None,
):
    def runner(scenario, protocol):
        reason = (
            reason_override
            if reason_override is not None
            else ("fall" if predicate(scenario.requested_severity) else "completed")
        )
        return _synthetic_episode(
            scenario.trial_index,
            reason=reason,
            axis_name=scenario.axis_name,
            severity=scenario.requested_severity,
            effective_severity=scenario.effective_severity,
            cmd_vel=scenario.cmd_vel,
            duration=protocol.effective_duration(),
            vx_rmse=vx_rmse,
            trajectory_sha256=scenario.scenario_sha256,
            push_events=[],
            episode_seed=scenario.episode_seed,
            disturbance_seed=scenario.disturbance_seed,
            effective_parameters={"severity": scenario.requested_severity},
        )

    return runner


def _evaluate_synthetic(
    protocol: EvaluationProtocol,
    axis_spec,
    ledger: SeedLedger,
    predicate,
    *,
    search: SearchConfig | None = None,
    vx_rmse: float = 0.2,
    reason_override: str | None = None,
) -> BisectionResult:
    def evaluate_batch(severity: float):
        point_protocol = protocol.with_overrides(
            axis_name=axis_spec.name, severity=float(severity)
        )
        return evaluate_policy_batch(
            None,
            None,
            axis_spec,
            severity,
            point_protocol,
            seed_ledger=ledger,
            episode_runner=_synthetic_runner(
                predicate, vx_rmse=vx_rmse, reason_override=reason_override
            ),
        )

    return find_robustness_radius(
        None,
        None,
        axis_spec,
        protocol,
        seed_ledger=ledger,
        search=search,
        evaluate_batch=evaluate_batch,
    )


# ---------------------------------------------------------------------------
# Test 1: Wilson reference values and validation
# ---------------------------------------------------------------------------
def _reference_wilson(
    k: int, n: int, confidence: float
) -> tuple[float, float, float]:
    z = statistics.NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    p = k / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = (
        z
        * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        / denominator
    )
    return p, max(0.0, center - half), min(1.0, center + half)


def test_01_wilson_reference_values_and_validation() -> None:
    reference = {
        10: 0.2775327998628892,
        20: 0.16112515805281938,
        64: 0.05662405979280534,
    }
    for n, expected_high in reference.items():
        p_hat, low, high = wilson_score_interval(0, n, 0.95)
        assert p_hat == 0.0
        assert low == 0.0
        assert high == pytest.approx(expected_high, rel=1e-10)
        assert high < 1.0

    p_hat, low, high = wilson_score_interval(10, 10, 0.95)
    assert p_hat == 1.0
    assert high == 1.0
    assert low == pytest.approx(0.7224672001371107, rel=1e-10)

    independent = _reference_wilson(5, 20, 0.95)
    measured = wilson_score_interval(5, 20, 0.95)
    assert measured[0] == pytest.approx(independent[0], rel=0.0, abs=1e-15)
    assert measured[1] == pytest.approx(independent[1], rel=0.0, abs=1e-12)
    assert measured[2] == pytest.approx(independent[2], rel=0.0, abs=1e-12)
    assert 0.0 <= measured[1] <= measured[0] <= measured[2] <= 1.0

    for bad_n in (0, -1):
        with pytest.raises(ValueError):
            wilson_score_interval(0, bad_n)
    for bad_k in (-1, 11):
        with pytest.raises(ValueError):
            wilson_score_interval(bad_k, 10)
    for bad_confidence in (0.0, 1.0, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            wilson_score_interval(0, 10, bad_confidence)
    with pytest.raises(ValueError):
        wilson_score_interval(0.0, 10)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        wilson_score_interval(True, 10)  # type: ignore[arg-type]
    assert required_zero_fall_trials(0.95, 0.10) == 35


# ---------------------------------------------------------------------------
# Test 2: batch aggregation and failure classification
# ---------------------------------------------------------------------------
def test_02_batch_aggregation_and_failure_classification() -> None:
    episodes = [
        _synthetic_episode(i, vx_rmse=0.1, duration=4.0) for i in range(16)
    ] + [
        _synthetic_episode(16, reason="fall", vx_rmse=0.3, survival=1.0),
        _synthetic_episode(17, reason="fall", vx_rmse=0.3, survival=1.0),
        _synthetic_episode(18, reason="numerical_failure"),
        _synthetic_episode(19, reason="numerical_failure"),
    ]
    metrics = compute_batch_metrics(episodes, expected_n_trials=20)
    assert metrics.n_requested == 20
    assert metrics.n_attempted == 20
    assert metrics.n_valid == 18
    assert metrics.n_completed == 16
    assert metrics.n_falls == 2
    assert metrics.n_numerical_failures == 2
    assert metrics.n_invalid == 2
    assert metrics.n_missing == 0
    assert metrics.fall_rate == pytest.approx(2 / 18)
    assert metrics.survival_rate == pytest.approx(16 / 18)
    assert metrics.batch_complete is True
    assert metrics.batch_valid is False
    assert metrics.acceptance_eligible is False
    assert metrics.statistical_interpretation == "invalid_batch"
    assert metrics.wilson_applicable is False
    assert metrics.vx_rmse_mean == pytest.approx((16 * 0.1 + 2 * 0.3) / 18)
    assert metrics.completed_vx_rmse_mean == pytest.approx(0.1)
    assert metrics.mean_survival_time == pytest.approx(
        (16 * 4.0 + 2 * 1.0) / 18
    )
    decision = evaluate_acceptance(metrics, 0.10, "empirical")
    assert decision.status == "invalid_batch"
    assert decision.accepted is None
    json.dumps(metrics.to_dict(), allow_nan=False)

    mixed = [
        _synthetic_episode(0),
        _synthetic_episode(1, reason="fall", survival=1.0),
        _synthetic_episode(2, reason="numerical_failure"),
        _synthetic_episode(3, reason="inference_error"),
        _synthetic_episode(4, reason="simulation_error"),
    ]
    mixed_metrics = compute_batch_metrics(mixed, expected_n_trials=5)
    assert mixed_metrics.n_valid == 2
    assert mixed_metrics.n_numerical_failures == 1
    assert mixed_metrics.n_inference_errors == 1
    assert mixed_metrics.n_simulation_errors == 1
    assert mixed_metrics.n_invalid == 3
    assert mixed_metrics.batch_valid is False

    incomplete = compute_batch_metrics(
        episodes[:10], expected_n_trials=20
    )
    assert incomplete.n_missing == 10
    assert incomplete.batch_complete is False
    assert incomplete.batch_valid is False
    assert incomplete.n_invalid == 10


# ---------------------------------------------------------------------------
# Test 3: seed ledger determinism
# ---------------------------------------------------------------------------
def test_03_seed_ledger_determinism(tmp_path: Path) -> None:
    protocol, disturbance, axis = _protocol(
        "development", axis_name="push_impulse_mps", severity=0.0
    )
    first = SeedLedger.from_protocol(protocol, axis)
    second = SeedLedger.from_protocol(protocol, axis)
    assert first.to_dict() == second.to_dict()
    assert first.ledger_sha256 == second.ledger_sha256
    assert len({trial.episode_seed for trial in first.trials}) == first.n_trials
    assert len({trial.command_seed for trial in first.trials}) == first.n_trials
    assert len({trial.disturbance_seed for trial in first.trials}) == first.n_trials

    ordered = [
        derive_seed(
            "command",
            master_seed=protocol.master_seed,
            protocol_id=protocol.protocol_id,
            protocol_version=protocol.protocol_version,
            scenario_profile=protocol.scenario_profile.name,
            trial_index=index,
        )
        for index in (9, 2, 5, 0)
    ]
    reverse = [
        derive_seed(
            "command",
            master_seed=protocol.master_seed,
            protocol_id=protocol.protocol_id,
            protocol_version=protocol.protocol_version,
            scenario_profile=protocol.scenario_profile.name,
            trial_index=index,
        )
        for index in (0, 5, 2, 9)
    ]
    assert ordered == list(reversed(reverse))

    changed_master = protocol.with_overrides(master_seed=protocol.master_seed + 1)
    changed_ledger = SeedLedger.from_protocol(changed_master, axis)
    assert changed_ledger.ledger_sha256 != first.ledger_sha256
    assert any(
        a.cmd_vel != b.cmd_vel
        for a, b in zip(first.trials, changed_ledger.trials)
    )

    extended = SeedLedger.from_protocol(protocol, axis, n_trials=64)
    prefix = extended.prefix(20)
    assert prefix.to_dict() == first.to_dict()
    assert prefix.ledger_sha256 == first.ledger_sha256

    ledger_path = tmp_path / "ledger.json"
    first.export_json(ledger_path)
    reloaded = SeedLedger.load_json(ledger_path)
    assert reloaded.to_dict() == first.to_dict()
    csv_path = tmp_path / "ledger.csv"
    first.export_csv(csv_path)
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    assert len(rows) == first.n_trials
    assert "scenario_id" in reader.fieldnames
    assert "episode_seed" in reader.fieldnames


# ---------------------------------------------------------------------------
# Test 4: paired scenarios and statistical applicability
# ---------------------------------------------------------------------------
def test_04_paired_scenarios_and_statistical_applicability() -> None:
    protocol, disturbance, axis = _protocol(
        "development", axis_name="push_impulse_mps", severity=0.0
    )
    ledger = SeedLedger.from_protocol(protocol, axis)
    assert all(
        0.15 <= trial.cmd_vel[0] <= 0.45
        and trial.cmd_vel[1] == 0.0
        and trial.cmd_vel[2] == 0.0
        for trial in ledger.trials
    )
    assert all(trial.deterministic_repeat is False for trial in ledger.trials)
    assert all(trial.disturbance_stochastic is True for trial in ledger.trials)

    severe = ledger.with_severity(0.8, axis)
    assert severe.ledger_sha256 == ledger.ledger_sha256
    for before, after in zip(ledger.trials, severe.trials):
        assert before.cmd_vel == after.cmd_vel
        assert before.episode_seed == after.episode_seed
        assert before.disturbance_seed == after.disturbance_seed

    scenario = ledger.trials[0]
    sim_a = G1MujocoSim()
    sim_b = G1MujocoSim()
    injector_a = DisturbanceInjector(sim_a, disturbance)
    injector_b = DisturbanceInjector(sim_b, disturbance)
    try:
        for sim, injector in ((sim_a, injector_a), (sim_b, injector_b)):
            sim.reset(seed=scenario.episode_seed)
            injector.apply(
                "push_impulse_mps",
                0.8,
                scenario.disturbance_seed,
            )
            sim.data.time = 1.0
            assert injector.before_physics_substep() is True
        np.testing.assert_array_equal(
            sim_a.data.qvel[0:2], sim_b.data.qvel[0:2]
        )
    finally:
        injector_a.clear_disturbances()
        injector_b.clear_disturbances()

    noise_protocol, noise_disturbance, noise_axis = _protocol(
        "development", axis_name="obs_noise_scale", severity=1.5
    )
    noise_ledger = SeedLedger.from_protocol(noise_protocol, noise_axis)
    noise_scenario = noise_ledger.trials[0]
    base_std = noise_axis.mapping["base_std"]
    contract = load_contract()
    noise_a = ObservationNoiseModel(
        contract,
        base_std,
        seed=noise_scenario.disturbance_seed,
        severity=1.5,
    )
    noise_b = ObservationNoiseModel(
        contract,
        base_std,
        seed=noise_scenario.disturbance_seed,
        severity=1.5,
    )
    obs = np.linspace(-1.0, 1.0, 78, dtype=np.float32)
    np.testing.assert_array_equal(
        noise_a.transform(obs), noise_b.transform(obs)
    )

    deterministic_protocol, deterministic_disturbance, deterministic_axis = _protocol(
        "smoke", axis_name="friction_scale", severity=0.4
    )
    deterministic_ledger = SeedLedger.from_protocol(
        deterministic_protocol, deterministic_axis
    )
    assert all(
        trial.deterministic_repeat is True
        for trial in deterministic_ledger.trials
    )
    assert len({trial.scenario_sha256 for trial in deterministic_ledger.trials}) == 1
    deterministic_episodes = [
        _synthetic_episode(
            index,
            axis_name="friction_scale",
            severity=0.4,
            trajectory_sha256="1" * 64,
        )
        for index in range(4)
    ]
    metrics = compute_batch_metrics(
        deterministic_episodes,
        scenario_hashes=[t.scenario_sha256 for t in deterministic_ledger.trials],
        deterministic_repeat_flags=[
            t.deterministic_repeat for t in deterministic_ledger.trials
        ],
        expected_n_trials=4,
    )
    assert metrics.deterministic_repeat is True
    assert metrics.statistical_interpretation == "deterministic_repeat_only"
    assert metrics.wilson_applicable is False
    assert metrics.wilson_ci_low is None
    assert metrics.wilson_ci_high is None
    empirical = evaluate_acceptance(metrics, 0.10, "empirical")
    assert empirical.accepted is True
    wilson = evaluate_acceptance(metrics, 0.10, "wilson_upper")
    assert wilson.status == "statistical_criterion_not_applicable"
    assert wilson.accepted is None


# ---------------------------------------------------------------------------
# Test 5: cache content addressing and replay
# ---------------------------------------------------------------------------
def test_05_cache_content_addressing_and_replay(tmp_path: Path) -> None:
    protocol, disturbance, axis = _protocol(
        "smoke", axis_name="push_impulse_mps", severity=0.8
    )
    ledger = SeedLedger.from_protocol(protocol, axis)
    scenario = ledger.trials[0]
    context = _context()
    config = episode_cache_config(
        context,
        scenario,
        protocol,
        axis,
        protocol.effective_duration(),
    )
    key = canonical_sha256(config)
    episode = _synthetic_episode(
        0,
        severity=0.8,
        effective_severity=0.8,
        cmd_vel=scenario.cmd_vel,
        duration=protocol.effective_duration(),
        disturbance_seed=scenario.disturbance_seed,
    )
    cache = ResultCache(tmp_path)
    path = cache.put_episode(key, config, episode)
    assert path.is_file()
    loaded = cache.get_episode(key)
    assert loaded is not None
    assert loaded.to_dict() == episode.to_dict()

    fall_episode = _synthetic_episode(
        0,
        reason="fall",
        severity=0.8,
        effective_severity=0.8,
        cmd_vel=scenario.cmd_vel,
        duration=protocol.effective_duration(),
        survival=1.0,
        disturbance_seed=scenario.disturbance_seed,
    )
    cache.put_episode(key, config, fall_episode)
    loaded_fall = cache.get_episode(key)
    assert loaded_fall is not None
    assert loaded_fall.termination_reason == "fall"

    calls = {"count": 0}

    def runner(scenario_obj, protocol_obj):
        calls["count"] += 1
        return _synthetic_episode(
            scenario_obj.trial_index,
            severity=scenario_obj.requested_severity,
            effective_severity=scenario_obj.effective_severity,
            cmd_vel=scenario_obj.cmd_vel,
            duration=protocol_obj.effective_duration(),
            episode_seed=scenario_obj.episode_seed,
            disturbance_seed=scenario_obj.disturbance_seed,
            trajectory_sha256=scenario_obj.scenario_sha256,
        )

    small_protocol = protocol.with_overrides(n_trials=2)
    small_ledger = SeedLedger.from_protocol(small_protocol, axis)
    eval_cache = ResultCache(tmp_path / "eval_cache")
    first = evaluate_policy_batch(
        None,
        None,
        axis,
        0.8,
        small_protocol,
        seed_ledger=small_ledger,
        cache=eval_cache,
        cache_context=context,
        episode_runner=runner,
    )
    assert first.cache_hits == 0
    assert first.cache_misses == 2
    calls_after_first = calls["count"]
    second = evaluate_policy_batch(
        None,
        None,
        axis,
        0.8,
        small_protocol,
        seed_ledger=small_ledger,
        cache=eval_cache,
        cache_context=context,
        episode_runner=runner,
    )
    assert second.cache_hits == small_protocol.n_trials
    assert second.cache_misses == 0
    assert calls["count"] == calls_after_first
    assert second.batch_metrics.to_dict() == first.batch_metrics.to_dict()

    failure_cache = ResultCache(tmp_path / "failure_cache")
    failure_result = evaluate_policy_batch(
        None,
        None,
        axis,
        0.8,
        small_protocol,
        seed_ledger=small_ledger,
        cache=failure_cache,
        cache_context=context,
        episode_runner=_synthetic_runner(lambda severity: False, reason_override="numerical_failure"),
    )
    assert failure_result.batch_metrics.n_invalid == small_protocol.n_trials
    for episode_key in failure_result.episode_cache_keys:
        assert episode_key is not None
        assert failure_cache.get_episode(episode_key) is None
    assert (failure_cache.root / "ledger_index.csv").is_file()


# ---------------------------------------------------------------------------
# Test 6: cache invalidation and corruption handling
# ---------------------------------------------------------------------------
def test_06_cache_invalidation_and_corruption(tmp_path: Path) -> None:
    protocol, disturbance, axis = _protocol(
        "smoke", axis_name="push_impulse_mps", severity=0.8
    )
    ledger = SeedLedger.from_protocol(protocol, axis)
    scenario = ledger.trials[0]
    context = _context()
    base_config = episode_cache_config(
        context, scenario, protocol, axis, protocol.effective_duration()
    )
    base_key = canonical_sha256(base_config)

    def key_for(ctx=None, proto=None, axis_spec=None, scen=None):
        return canonical_sha256(
            episode_cache_config(
                ctx or context,
                scen or scenario,
                proto or protocol,
                axis_spec or axis,
                (proto or protocol).effective_duration(),
            )
        )

    assert key_for(ctx=replace(context, policy_onnx_sha256="1" * 64)) != base_key
    assert key_for(ctx=replace(context, policy_sidecar_sha256="2" * 64)) != base_key
    assert key_for(ctx=replace(context, contract_sha256="3" * 64)) != base_key
    assert key_for(ctx=replace(context, model_fingerprint="4" * 64)) != base_key
    assert key_for(ctx=replace(context, disturbance_config_sha256="5" * 64)) != base_key
    assert key_for(ctx=replace(context, evaluator_fingerprint="6" * 64)) != base_key
    changed_mapping = axis.model_copy(
        update={"mapping": {**axis.mapping, "cache_probe": 1}}
    )
    assert key_for(axis_spec=changed_mapping) != base_key
    assert key_for(scen=scenario.model_copy(update={"requested_severity": 1.0})) != base_key
    assert key_for(scen=scenario.model_copy(update={"cmd_vel": (0.1, 0.0, 0.0)})) != base_key
    assert key_for(scen=scenario.model_copy(update={"episode_seed": 123})) != base_key
    assert key_for(scen=scenario.model_copy(update={"initial_state_strategy": "perturbed"})) != base_key
    assert key_for(proto=protocol.with_overrides(duration_sec=5.0)) != base_key

    confidence_changed = protocol.with_overrides(confidence=0.90)
    assert key_for(proto=confidence_changed) == base_key
    keys = [canonical_sha256(base_config)]
    batch_a = batch_cache_config(
        keys,
        n_requested=protocol.n_trials,
        confidence=0.95,
        acceptance_mode="empirical",
        max_fall_rate=0.10,
        tracking_thresholds=None,
        protocol_sha256=protocol.digest(),
        seed_ledger_sha256=ledger.ledger_sha256,
    )
    batch_b = batch_cache_config(
        keys,
        n_requested=protocol.n_trials,
        confidence=0.90,
        acceptance_mode="empirical",
        max_fall_rate=0.10,
        tracking_thresholds=None,
        protocol_sha256=confidence_changed.digest(),
        seed_ledger_sha256=ledger.ledger_sha256,
    )
    assert canonical_sha256(batch_a) != canonical_sha256(batch_b)
    search_a = search_cache_config(
        context=context,
        protocol=protocol,
        axis_spec=axis,
        seed_ledger_sha256=ledger.ledger_sha256,
        acceptance_mode="empirical",
        max_fall_rate=0.10,
        screening_points=3,
        tol=0.1,
        max_iterations=2,
        max_evaluations=5,
    )
    search_b = {**search_a, "max_fall_rate": 0.20}
    assert canonical_sha256(search_a) != canonical_sha256(search_b)

    cache = ResultCache(tmp_path)
    episode = _synthetic_episode(
        0,
        severity=0.8,
        cmd_vel=scenario.cmd_vel,
        duration=protocol.effective_duration(),
        disturbance_seed=scenario.disturbance_seed,
    )
    path = cache.put_episode(base_key, base_config, episode)
    assert cache.get_episode(base_key) is not None
    path.write_text("{not valid json", encoding="utf-8")
    assert cache.get_episode(base_key) is None

    cache.put_episode(base_key, base_config, episode)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["result"]["vx_rmse"] = 999.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert cache.get_episode(base_key) is None

    partial = path.with_name(f".{path.name}.tmp")
    partial.write_text("{}", encoding="utf-8")
    assert cache.has_episode(base_key) is False
    cache.put_episode(base_key, base_config, episode)
    with pytest.raises(ValueError):
        cache.put_record("episode", "0" * 64, base_config, episode.to_dict())


# ---------------------------------------------------------------------------
# Test 7: synthetic monotonic bisection convergence
# ---------------------------------------------------------------------------
def test_07_synthetic_monotonic_bisection() -> None:
    protocol, disturbance, axis = _protocol(
        "development",
        axis_name="push_impulse_mps",
        severity=0.0,
        scenario_profile=ScenarioProfile(
            name="sampled_forward",
            command_bounds=CommandBounds(
                vx=(0.15, 0.45), vy=(0.0, 0.0), wz=(0.0, 0.0)
            ),
        ),
    )
    ledger = SeedLedger.from_protocol(protocol, axis)
    threshold = 0.6 * axis.severity_max
    search = SearchConfig(
        screening_points=5,
        tol=0.02,
        max_iterations=10,
        max_evaluations=20,
    )
    result = _evaluate_synthetic(
        protocol,
        axis,
        ledger,
        lambda severity: severity >= threshold,
        search=search,
    )
    assert result.policy_id == "synthetic"
    assert result.status in ("monotonic_converged",)
    assert result.robustness_radius is not None
    assert result.robustness_radius <= threshold + 1e-12
    assert result.first_failing_severity is not None
    assert result.first_failing_severity > result.robustness_radius
    assert result.normalized_radius is not None
    assert result.normalized_radius <= 0.6 + 1e-12
    assert result.normalized_bracket_width is not None
    assert result.normalized_bracket_width <= search.tol + 1e-9
    assert result.n_unique_evaluations <= search.max_evaluations
    assert result.seed_ledger_sha256 == ledger.ledger_sha256
    assert result.cache_hits == 0
    assert result.simulator_episodes_executed == 0

    budget_search = SearchConfig(
        screening_points=5,
        tol=0.02,
        max_iterations=10,
        max_evaluations=5,
    )
    budget_result = _evaluate_synthetic(
        protocol,
        axis,
        ledger,
        lambda severity: severity >= threshold,
        search=budget_search,
    )
    assert budget_result.status == "budget_exhausted"
    assert budget_result.termination_reason == "max_evaluations"
    assert budget_result.n_unique_evaluations == 5
    assert budget_result.robustness_radius == pytest.approx(
        0.5 * axis.severity_max
    )


# ---------------------------------------------------------------------------
# Test 8: nominal failure and upper-bound censoring
# ---------------------------------------------------------------------------
def test_08_nominal_failure_and_upper_bound_censoring() -> None:
    protocol, disturbance, axis = _protocol(
        "smoke", axis_name="push_impulse_mps", severity=0.0
    )
    ledger = SeedLedger.from_protocol(protocol, axis)
    search = SearchConfig(
        screening_points=3,
        tol=0.1,
        max_iterations=2,
        max_evaluations=5,
    )

    nominal_fail = _evaluate_synthetic(
        protocol, axis, ledger, lambda severity: True, search=search
    )
    assert nominal_fail.status == "nominal_failed"
    assert nominal_fail.nominal_passed is False
    assert nominal_fail.robustness_radius is None
    assert nominal_fail.normalized_radius is None
    assert nominal_fail.nominal_metrics is not None

    all_pass = _evaluate_synthetic(
        protocol, axis, ledger, lambda severity: False, search=search
    )
    assert all_pass.status == "upper_bound_censored"
    assert all_pass.upper_bound_censored is True
    assert all_pass.robustness_radius == pytest.approx(axis.severity_max)
    assert all_pass.normalized_radius == pytest.approx(1.0)
    assert all_pass.first_failing_severity is None
    assert all_pass.n_unique_evaluations == search.screening_points

    tracking_protocol = protocol.with_overrides(
        tracking_thresholds=TrackingThresholds(
            max_vx_rmse=0.01,
            max_vy_rmse=0.01,
            max_wz_rmse=0.01,
        )
    )
    tracking_fail = _evaluate_synthetic(
        tracking_protocol,
        axis,
        ledger,
        lambda severity: False,
        search=search,
        vx_rmse=0.2,
    )
    assert tracking_fail.status == "nominal_tracking_failed"
    assert tracking_fail.nominal_passed is True
    assert tracking_fail.nominal_tracking_status == "tracking_not_qualified"
    assert tracking_fail.robustness_radius is None

    invalid = _evaluate_synthetic(
        protocol,
        axis,
        ledger,
        lambda severity: False,
        search=search,
        reason_override="numerical_failure",
    )
    assert invalid.status == "invalid_nominal_batch"
    assert invalid.robustness_radius is None


# ---------------------------------------------------------------------------
# Test 9: non-monotonic and quantized response handling
# ---------------------------------------------------------------------------
def test_09_non_monotonic_and_quantized_handling() -> None:
    protocol, disturbance, axis = _protocol(
        "development", axis_name="push_impulse_mps", severity=0.0
    )
    ledger = SeedLedger.from_protocol(protocol, axis)
    search = SearchConfig(
        screening_points=7,
        tol=0.02,
        max_iterations=10,
        max_evaluations=20,
    )

    def non_monotonic(severity: float) -> bool:
        return 0.32 * axis.severity_max <= severity <= 0.72 * axis.severity_max

    result = _evaluate_synthetic(
        protocol, axis, ledger, non_monotonic, search=search
    )
    assert result.status == "non_monotonic"
    assert result.monotonicity_violated is True
    assert result.robustness_radius is not None
    assert result.robustness_radius < 0.32 * axis.severity_max
    assert result.largest_tested_passing_severity == pytest.approx(
        axis.severity_max
    )
    assert result.first_failing_severity is not None

    delay_protocol, delay_disturbance, delay_axis = _protocol(
        "smoke", axis_name="actuator_delay_ms", severity=0.0
    )
    delay_ledger = SeedLedger.from_protocol(delay_protocol, delay_axis)
    calls = {"count": 0}

    def effective_key(severity: float) -> str:
        return "low" if severity < 30.0 else "high"

    def evaluate_batch(severity: float):
        calls["count"] += 1
        point_protocol = delay_protocol.with_overrides(
            axis_name=delay_axis.name, severity=severity
        )
        return evaluate_policy_batch(
            None,
            None,
            delay_axis,
            severity,
            point_protocol,
            seed_ledger=delay_ledger,
            episode_runner=_synthetic_runner(
                lambda value: value >= 30.0
            ),
        )

    quantized = find_robustness_radius(
        None,
        None,
        delay_axis,
        delay_protocol,
        seed_ledger=delay_ledger,
        search=SearchConfig(
            screening_points=3,
            tol=0.001,
            max_iterations=10,
            max_evaluations=20,
        ),
        evaluate_batch=evaluate_batch,
        effective_key_fn=effective_key,
    )
    assert quantized.status == "quantized"
    assert quantized.termination_reason == "quantized"
    assert quantized.n_unique_evaluations == 2
    assert calls["count"] == 2

    unique_calls = {"count": 0}

    def unique_evaluate_batch(severity: float):
        unique_calls["count"] += 1
        point_protocol = delay_protocol.with_overrides(
            axis_name=delay_axis.name, severity=severity
        )
        return evaluate_policy_batch(
            None,
            None,
            delay_axis,
            severity,
            point_protocol,
            seed_ledger=delay_ledger,
            episode_runner=_synthetic_runner(
                lambda value: value >= 30.0
            ),
        )

    budget = find_robustness_radius(
        None,
        None,
        delay_axis,
        delay_protocol,
        seed_ledger=delay_ledger,
        search=SearchConfig(
            screening_points=3,
            tol=0.001,
            max_iterations=10,
            max_evaluations=3,
        ),
        evaluate_batch=unique_evaluate_batch,
        effective_key_fn=lambda severity: f"{severity:.12f}",
    )
    assert budget.status == "budget_exhausted"
    assert budget.termination_reason == "max_evaluations"
    assert budget.n_unique_evaluations == 3
    assert unique_calls["count"] == 3

    with pytest.raises(ValueError):
        SearchConfig(
            screening_points=5,
            tol=0.1,
            max_iterations=2,
            max_evaluations=3,
        )


# ---------------------------------------------------------------------------
# Test 10: acceptance modes and tracking qualification
# ---------------------------------------------------------------------------
def test_10_acceptance_modes_and_tracking_qualification() -> None:
    sampled = [
        _synthetic_episode(
            index,
            axis_name="push_impulse_mps",
            severity=0.0,
            trajectory_sha256=f"{index:064x}",
            push_events=[],
        )
        for index in range(20)
    ]
    metrics_20 = compute_batch_metrics(
        sampled, expected_n_trials=20, scenario_hashes=[f"h{i}" for i in range(20)]
    )
    assert metrics_20.batch_valid is True
    assert metrics_20.wilson_applicable is True
    empirical = evaluate_acceptance(metrics_20, 0.10, "empirical")
    wilson20 = evaluate_acceptance(metrics_20, 0.10, "wilson_upper")
    assert empirical.status == "pass"
    assert wilson20.status == "indeterminate"
    assert wilson20.accepted is None
    assert required_zero_fall_trials(0.95, 0.10) == 35

    sampled_64 = [
        _synthetic_episode(
            index,
            axis_name="push_impulse_mps",
            severity=0.0,
            trajectory_sha256=f"{index:064x}",
        )
        for index in range(64)
    ]
    metrics_64 = compute_batch_metrics(
        sampled_64,
        expected_n_trials=64,
        scenario_hashes=[f"h{i}" for i in range(64)],
    )
    wilson64 = evaluate_acceptance(metrics_64, 0.10, "wilson_upper")
    assert wilson64.status == "pass"
    assert wilson64.accepted is True

    one_fall = [
        _synthetic_episode(index, trajectory_sha256=f"{index:064x}")
        for index in range(9)
    ] + [_synthetic_episode(9, reason="fall", survival=1.0)]
    metrics_one_fall = compute_batch_metrics(
        one_fall, expected_n_trials=10, scenario_hashes=[f"f{i}" for i in range(10)]
    )
    overlapping = evaluate_acceptance(metrics_one_fall, 0.10, "wilson_upper")
    assert overlapping.status == "indeterminate"

    invalid = compute_batch_metrics(
        [_synthetic_episode(i, reason="numerical_failure") for i in range(8)],
        expected_n_trials=8,
        scenario_hashes=[f"n{i}" for i in range(8)],
    )
    assert evaluate_acceptance(invalid, 0.10, "empirical").status == "invalid_batch"
    assert evaluate_acceptance(invalid, 0.10, "wilson_upper").status == "invalid_batch"

    deterministic = [
        _synthetic_episode(
            i,
            axis_name="friction_scale",
            severity=0.4,
            trajectory_sha256="1" * 64,
        )
        for i in range(4)
    ]
    deterministic_metrics = compute_batch_metrics(
        deterministic,
        expected_n_trials=4,
        scenario_hashes=["same"] * 4,
        deterministic_repeat_flags=[True] * 4,
    )
    assert deterministic_metrics.statistical_interpretation == "deterministic_repeat_only"
    assert evaluate_acceptance(deterministic_metrics, 0.10, "wilson_upper").status == "statistical_criterion_not_applicable"
    assert evaluate_acceptance(deterministic_metrics, 0.10, "empirical").accepted is True

    tracking_fail = compute_batch_metrics(
        sampled[:4],
        expected_n_trials=4,
        scenario_hashes=[f"t{i}" for i in range(4)],
        tracking_thresholds=TrackingThresholds(
            max_vx_rmse=0.01, max_vy_rmse=0.01, max_wz_rmse=0.01
        ),
    )
    assert tracking_fail.tracking_status == "tracking_not_qualified"
    assert evaluate_acceptance(
        tracking_fail,
        0.10,
        "empirical",
        TrackingThresholds(
            max_vx_rmse=0.01, max_vy_rmse=0.01, max_wz_rmse=0.01
        ),
    ).status == "fail"

    tracking_pass = compute_batch_metrics(
        sampled[:4],
        expected_n_trials=4,
        scenario_hashes=[f"t{i}" for i in range(4)],
        tracking_thresholds=TrackingThresholds(
            max_vx_rmse=0.3, max_vy_rmse=0.3, max_wz_rmse=0.3
        ),
    )
    assert tracking_pass.tracking_status == "tracking_qualified"
    assert evaluate_acceptance(
        tracking_pass,
        0.10,
        "empirical",
        TrackingThresholds(
            max_vx_rmse=0.3, max_vy_rmse=0.3, max_wz_rmse=0.3
        ),
    ).accepted is True

    survival_only = compute_batch_metrics(
        sampled[:4],
        expected_n_trials=4,
        scenario_hashes=[f"s{i}" for i in range(4)],
    )
    assert survival_only.tracking_status == "tracking_not_evaluated"
    decision = evaluate_acceptance(survival_only, 0.10, "empirical")
    assert decision.status == "pass"
    assert decision.tracking_qualified is None


# ---------------------------------------------------------------------------
# Test 11: real MuJoCo end-to-end evaluation and cache replay
# ---------------------------------------------------------------------------
def test_11_real_mujoco_evaluation_and_cache_replay(tmp_path: Path) -> None:
    before_hashes = _artifact_hashes()
    config = load_benchmark_config("smoke")
    disturbance = config.disturbance_config()
    protocol = config.protocol.with_overrides(
        n_trials=2,
        duration_sec=1.5,
        scenario_profile=ScenarioProfile(
            name="sampled_forward",
            command_bounds=CommandBounds(
                vx=(0.2, 0.3), vy=(0.0, 0.0), wz=(0.0, 0.0)
            ),
        ),
        axis_name="push_impulse_mps",
        severity=0.4,
        cache_dir=str(tmp_path / "cache"),
    )
    protocol.validate_against(disturbance)
    axis = disturbance.axis(protocol.axis_name)
    ledger = SeedLedger.from_protocol(protocol, axis, severity=0.4)
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, disturbance)
    runner = OnnxPolicyRunner(ARTIFACTS / "full_dr_seed101.onnx")
    cache = ResultCache(tmp_path / "cache")
    try:
        cached = evaluate_policy_batch(
            sim,
            runner,
            axis,
            0.4,
            protocol,
            seed_ledger=ledger,
            cache=cache,
            disturbance_config=disturbance,
        )
        assert cached.batch_metrics.n_valid == 2
        assert cached.batch_metrics.batch_valid is True
        assert cached.policy_sha256 == runner.sidecar.onnx_sha256
        assert cached.policy_provenance["source"] == "fast_calibrated"
        assert all(episode.num_control_steps > 0 for episode in cached.episodes)
        assert [ep.cmd_vel for ep in cached.episodes] == [
            trial.cmd_vel for trial in ledger.trials
        ]
        assert [ep.episode_seed for ep in cached.episodes] == [
            trial.episode_seed for trial in ledger.trials
        ]
        assert [ep.disturbance_seed for ep in cached.episodes] == [
            trial.disturbance_seed for trial in ledger.trials
        ]

        replay = evaluate_policy_batch(
            sim,
            runner,
            axis,
            0.4,
            protocol,
            seed_ledger=ledger,
            cache=cache,
            disturbance_config=disturbance,
        )
        assert replay.cache_hits == 2
        assert replay.cache_misses == 0
        assert replay.simulator_episodes_executed == 0
        assert replay.batch_metrics.to_dict() == cached.batch_metrics.to_dict()
        assert replay.batch_result_key == cached.batch_result_key
        np.testing.assert_array_equal(
            sim.model.geom_friction, injector.nominal_geom_friction
        )
        assert float(sim.model.opt.timestep) == 0.001
        assert injector.get_active_disturbance()["active"] is False

        uncached = evaluate_policy_batch(
            sim,
            runner,
            axis,
            0.4,
            protocol,
            seed_ledger=ledger,
            cache=None,
            disturbance_config=disturbance,
        )
        assert uncached.batch_metrics.to_dict() == cached.batch_metrics.to_dict()
        assert uncached.simulator_episodes_executed == 2
        assert injector.get_active_disturbance()["active"] is False

        loo_runner = OnnxPolicyRunner(ARTIFACTS / "loo_no_push_seed101.onnx")
        loo = evaluate_policy_batch(
            sim,
            loo_runner,
            axis,
            0.4,
            protocol,
            seed_ledger=ledger,
            cache=None,
            disturbance_config=disturbance,
        )
        assert [ep.cmd_vel for ep in loo.episodes] == [
            ep.cmd_vel for ep in cached.episodes
        ]
        assert [ep.episode_seed for ep in loo.episodes] == [
            ep.episode_seed for ep in cached.episodes
        ]
        assert [ep.disturbance_seed for ep in loo.episodes] == [
            ep.disturbance_seed for ep in cached.episodes
        ]

        delay_protocol = protocol.with_overrides(
            axis_name="actuator_delay_ms",
            severity=20.3,
            duration_sec=1.0,
            cache_dir=str(tmp_path / "cache"),
        )
        delay_protocol.validate_against(disturbance)
        delay_axis = disturbance.axis("actuator_delay_ms")
        delay_ledger = SeedLedger.from_protocol(
            delay_protocol, delay_axis, severity=20.3
        )
        delay_result = evaluate_policy_batch(
            sim,
            runner,
            delay_axis,
            20.3,
            delay_protocol,
            seed_ledger=delay_ledger,
            cache=cache,
            disturbance_config=disturbance,
        )
        assert delay_result.requested_severity == pytest.approx(20.3)
        assert delay_result.effective_severity == pytest.approx(20.0)
        assert all(
            episode.requested_delay_ms == pytest.approx(20.3)
            and episode.effective_delay_ms == pytest.approx(20.0)
            for episode in delay_result.episodes
        )
        delay_replay = evaluate_policy_batch(
            sim,
            runner,
            delay_axis,
            20.3,
            delay_protocol,
            seed_ledger=delay_ledger,
            cache=cache,
            disturbance_config=disturbance,
        )
        assert delay_replay.cache_hits == 2
        assert delay_replay.simulator_episodes_executed == 0
        assert delay_replay.batch_metrics.to_dict() == delay_result.batch_metrics.to_dict()
        assert float(sim.model.opt.timestep) == 0.001
        np.testing.assert_array_equal(
            sim.model.geom_friction, injector.nominal_geom_friction
        )
    finally:
        injector.clear_disturbances()
        sim.detach_disturbance(injector)
    assert _artifact_hashes() == before_hashes


# ---------------------------------------------------------------------------
# Test 12: benchmark CLI, audit exports, and artifact integrity
# ---------------------------------------------------------------------------
def test_12_benchmark_cli_audit_and_artifact_integrity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before_hashes = _artifact_hashes()
    cache_dir = tmp_path / "cache"
    output = tmp_path / "evaluate.json"
    ledger_output = tmp_path / "ledger.json"
    rc = benchmark_cli_main(
        [
            "evaluate",
            "--preset",
            "smoke",
            "--policy-variant",
            "full_dr",
            "--policy-seed",
            "101",
            "--axis",
            "actuator_delay_ms",
            "--severity",
            "20.3",
            "--n-trials",
            "2",
            "--duration",
            "1.0",
            "--master-seed",
            "2026",
            "--scenario-profile",
            "fixed_forward",
            "--cache-dir",
            str(cache_dir),
            "--output",
            str(output),
            "--ledger-output",
            str(ledger_output),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    payload = json.loads(output.read_text(encoding="utf-8"))
    batch = payload["batch_result"]
    assert batch["requested_severity"] == pytest.approx(20.3)
    assert batch["effective_severity"] == pytest.approx(20.0)
    assert batch["effective_parameters"]["effective_delay_ms"] == pytest.approx(20.0)
    assert batch["policy_provenance"]["source"] == "fast_calibrated"
    assert payload["acceptance"]["status"] in (
        "pass",
        "fail",
        "indeterminate",
        "statistical_criterion_not_applicable",
    )
    ledger = SeedLedger.load_json(ledger_output)
    assert ledger.n_trials == 2
    assert ledger.axis_name == "actuator_delay_ms"
    csv_ledger = tmp_path / "ledger.csv"
    ledger.export_csv(csv_ledger)
    assert csv_ledger.is_file()
    with csv_ledger.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert "scenario_id" in (reader.fieldnames or [])
        assert len(list(reader)) == 2

    audit_path = cache_dir / "ledger_index.csv"
    assert audit_path.is_file()
    with audit_path.open("r", encoding="utf-8", newline="") as stream:
        audit_rows = list(csv.DictReader(stream))
    assert audit_rows
    episode_rows = [
        row for row in audit_rows if row["record_type"] == "episode"
    ]
    assert episode_rows
    for row in episode_rows:
        key = row["key"]
        assert (cache_dir / "episodes" / f"{key}.json").is_file()
        assert row["cache_status"] in (
            "computed",
            "hit",
            "miss",
            "computed_invalid",
        )
    batch_rows = [row for row in audit_rows if row["record_type"] == "batch"]
    assert batch_rows
    for row in batch_rows:
        assert (cache_dir / "batches" / f"{row['key']}.json").is_file()

    radius_output = tmp_path / "radius.json"
    radius_rc = benchmark_cli_main(
        [
            "radius",
            "--preset",
            "smoke",
            "--policy-variant",
            "full_dr",
            "--policy-seed",
            "101",
            "--axis",
            "push_impulse_mps",
            "--n-trials",
            "2",
            "--duration",
            "1.0",
            "--master-seed",
            "2026",
            "--scenario-profile",
            "fixed_forward",
            "--screening-points",
            "3",
            "--max-iter",
            "1",
            "--max-evaluations",
            "4",
            "--tol",
            "0.2",
            "--acceptance-mode",
            "empirical",
            "--cache-dir",
            str(cache_dir),
            "--output",
            str(radius_output),
        ]
    )
    captured = capsys.readouterr()
    assert radius_rc == 0, captured.err
    radius_payload = json.loads(radius_output.read_text(encoding="utf-8"))
    bisection = radius_payload["bisection_result"]
    assert bisection["axis_name"] == "push_impulse_mps"
    assert bisection["probed_points"]
    assert bisection["status"] in (
        "monotonic_converged",
        "upper_bound_censored",
        "non_monotonic",
        "indeterminate",
        "nominal_failed",
        "nominal_tracking_failed",
        "budget_exhausted",
        "quantized",
    )

    invalid_rc = benchmark_cli_main(
        [
            "evaluate",
            "--preset",
            "smoke",
            "--axis",
            "push_impulse_mps",
            "--severity",
            "99",
            "--n-trials",
            "2",
            "--duration",
            "1.0",
            "--cache-dir",
            str(cache_dir),
        ]
    )
    captured = capsys.readouterr()
    assert invalid_rc == 2
    assert "error:" in captured.err

    ambiguous_rc = benchmark_cli_main(
        [
            "evaluate",
            "--preset",
            "smoke",
            "--scenario-profile",
            "sampled_forward",
            "--vx",
            "0.3",
            "--n-trials",
            "2",
            "--duration",
            "1.0",
            "--cache-dir",
            str(cache_dir),
        ]
    )
    captured = capsys.readouterr()
    assert ambiguous_rc == 2
    assert "error:" in captured.err
    assert _artifact_hashes() == before_hashes
