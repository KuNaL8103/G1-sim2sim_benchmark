"""Seven-axis Sim2Sim disturbance suite tests."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import sys
import time
import uuid
from pathlib import Path

import mujoco
import numpy as np
import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts" / "policies"
GOLDEN = REPO_ROOT / "artifacts" / "golden_traces"

try:
    from g1_sim2sim.contract import assemble_observation, load_contract
    from g1_sim2sim.disturbances import (
        CANONICAL_AXES,
        DisturbanceConfig,
        DisturbanceInjector,
        ObservationNoiseModel,
        load_disturbance_config,
        parse_disturbance_command,
        run_disturbed_episode,
    )
    from g1_sim2sim.inference import OnnxPolicyRunner
    from g1_sim2sim.parity import verify_sim2sim_parity
    from g1_sim2sim.sim import G1MujocoSim
except ModuleNotFoundError:  # Allow running in-place before the first build.
    sys.path.insert(0, str(REPO_ROOT / "src" / "g1_sim2sim"))
    from g1_sim2sim.contract import assemble_observation, load_contract
    from g1_sim2sim.disturbances import (
        CANONICAL_AXES,
        DisturbanceConfig,
        DisturbanceInjector,
        ObservationNoiseModel,
        load_disturbance_config,
        parse_disturbance_command,
        run_disturbed_episode,
    )
    from g1_sim2sim.inference import OnnxPolicyRunner
    from g1_sim2sim.parity import verify_sim2sim_parity
    from g1_sim2sim.sim import G1MujocoSim


@pytest.fixture(scope="module")
def config() -> DisturbanceConfig:
    return load_disturbance_config()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _policy_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(ARTIFACTS.glob("*")):
        if path.is_file() and (
            path.suffix == ".onnx" or path.name.endswith(".meta.json")
        ):
            hashes[path.name] = _sha256(path)
    return hashes


# ---------------------------------------------------------------------------
# Test 1: configuration loading and validation
# ---------------------------------------------------------------------------
def test_01_configuration_loading_and_validation(
    config: DisturbanceConfig,
) -> None:
    expected_max = {
        "friction_scale": 0.90,
        "payload_mass_kg": 18.0,
        "push_impulse_mps": 2.5,
        "actuator_delay_ms": 60.0,
        "obs_noise_scale": 5.0,
        "pd_kp_kd_drop": 0.75,
        "solver_dt_scale": 4.0,
    }
    assert config.axis_names == CANONICAL_AXES
    for name in CANONICAL_AXES:
        spec = config.axis(name)
        assert spec.name == name
        assert spec.nominal_severity == 0.0
        assert spec.severity_min == 0.0
        assert spec.severity_max == pytest.approx(expected_max[name])
        assert spec.description
        assert spec.unit
        assert spec.stress_direction
        assert spec.mapping["kind"]
        assert config.quantize_severity(name, 0.0) == 0.0

    for bad in (float("nan"), float("inf"), -0.1, 1.0):
        with pytest.raises(ValueError):
            config.validate_severity("friction_scale", bad)
    with pytest.raises(KeyError):
        config.validate_severity("not_an_axis", 0.1)
    with pytest.raises(ValueError):
        parse_disturbance_command("not json", config)
    with pytest.raises(ValueError):
        parse_disturbance_command(
            '{"axis":"friction_scale","severity":NaN}', config
        )
    with pytest.raises(ValueError):
        parse_disturbance_command(
            '{"axis":"friction_scale","severity":Infinity}', config
        )
    with pytest.raises(ValueError):
        parse_disturbance_command(
            '{"axis":"unknown_axis","severity":0.1}', config
        )
    with pytest.raises(ValueError):
        parse_disturbance_command(
            '{"axis":"friction_scale","severity":2.0}', config
        )
    with pytest.raises(ValueError):
        parse_disturbance_command(
            '{"axis":"friction_scale","severity":0.1,'
            '"unexpected":true}',
            config,
        )

    payload = config.model_dump(mode="python")

    def assert_rejected(mutator) -> None:
        data = copy.deepcopy(payload)
        mutator(data)
        with pytest.raises(ValidationError):
            DisturbanceConfig.model_validate(data)

    assert_rejected(lambda data: data["axes"].pop("friction_scale"))
    assert_rejected(
        lambda data: data["axes"].__setitem__(
            "not_an_axis", copy.deepcopy(data["axes"]["friction_scale"])
        )
    )
    assert_rejected(
        lambda data: data["axes"]["friction_scale"].__setitem__(
            "severity_max", 0.0
        )
    )
    assert_rejected(
        lambda data: data["axes"]["friction_scale"].__setitem__(
            "nominal_severity", 1.0
        )
    )
    assert_rejected(
        lambda data: data["axes"]["actuator_delay_ms"].__setitem__(
            "quantization", -1.0
        )
    )
    assert_rejected(
        lambda data: data["axes"]["friction_scale"]["mapping"].__setitem__(
            "kind", "wrong_kind"
        )
    )
    assert_rejected(
        lambda data: data["axes"]["friction_scale"]["mapping"].__setitem__(
            "multiplier_per_severity", -2.0
        )
    )
    assert_rejected(
        lambda data: data["axes"]["obs_noise_scale"]["mapping"][
            "base_std"
        ].pop("dof_vel_std")
    )
    assert_rejected(
        lambda data: data["axes"]["pd_kp_kd_drop"]["mapping"].__setitem__(
            "kp_slope", -2.0
        )
    )
    assert_rejected(
        lambda data: data["axes"]["solver_dt_scale"].__setitem__(
            "severity_max", 10.0
        )
    )

    # Invalid requests must not mutate an active simulator disturbance.
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, config)
    try:
        injector.apply("friction_scale", 0.4, 101)
        before_friction = sim.model.geom_friction.copy()
        before_state = injector.get_active_disturbance()
        for axis_name, severity in (
            ("not_an_axis", 0.1),
            ("friction_scale", float("nan")),
            ("friction_scale", float("inf")),
            ("friction_scale", 2.0),
        ):
            with pytest.raises((KeyError, ValueError)):
                injector.apply(axis_name, severity, 101)
            np.testing.assert_array_equal(
                sim.model.geom_friction, before_friction
            )
            assert (
                injector.get_active_disturbance()["axis"]
                == before_state["axis"]
            )
            assert injector.get_active_disturbance()["severity"] == pytest.approx(
                before_state["severity"]
            )
    finally:
        injector.clear_disturbances()


# ---------------------------------------------------------------------------
# Test 2: friction mutation and restoration
# ---------------------------------------------------------------------------
def test_02_friction_mutation_and_restoration(
    config: DisturbanceConfig,
) -> None:
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, config)
    try:
        nominal = injector.nominal_geom_friction.copy()
        ids = injector.friction_geom_ids
        names = [name for name in ("floor", "left_foot_geom", "right_foot_geom")]
        assert ids == tuple(
            mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in names
        )

        injector.apply("friction_scale", 0.4, 101)
        expected = nominal.copy()
        expected[list(ids), 0] *= 0.6
        np.testing.assert_array_equal(sim.model.geom_friction, expected)
        assert injector.get_active_disturbance()["effective_parameters"][
            "friction_multiplier"
        ] == pytest.approx(0.6)

        # Non-target geoms and torsional/rolling components are untouched.
        mask = np.ones(sim.model.ngeom, dtype=bool)
        mask[list(ids)] = False
        np.testing.assert_array_equal(
            sim.model.geom_friction[mask], nominal[mask]
        )
        np.testing.assert_array_equal(
            sim.model.geom_friction[list(ids), 1:], nominal[list(ids), 1:]
        )

        # The contact pair must be the actual floor/foot pair at the home pose,
        # and MuJoCo's priority-equal average mixing gives the scaled mean.
        sim.reset()
        mujoco.mj_forward(sim.model, sim.data)
        contact_pairs = {
            frozenset((int(contact.geom1), int(contact.geom2)))
            for contact in sim.data.contact[: sim.data.ncon]
        }
        floor_id, left_id, right_id = ids
        assert frozenset((floor_id, left_id)) in contact_pairs
        assert frozenset((floor_id, right_id)) in contact_pairs
        effective_contact = 0.5 * (
            sim.model.geom_friction[floor_id, 0]
            + sim.model.geom_friction[left_id, 0]
        )
        assert effective_contact == pytest.approx(0.95 * 0.6, abs=1e-12)

        # Reapplying the same severity must not compound the multiplier.
        injector.apply("friction_scale", 0.4, 101)
        np.testing.assert_array_equal(sim.model.geom_friction, expected)

        injector.clear_disturbances()
        np.testing.assert_array_equal(sim.model.geom_friction, nominal)
        assert injector.get_active_disturbance()["active"] is False
    finally:
        injector.clear_disturbances()


# ---------------------------------------------------------------------------
# Test 3: payload mass and CoM mutation
# ---------------------------------------------------------------------------
def test_03_payload_mass_and_com_mutation(
    config: DisturbanceConfig,
) -> None:
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, config)
    try:
        nominal_total = injector.nominal_total_mass
        torso = injector.torso_body_id
        nominal_mass = injector.nominal_body_mass[torso]
        nominal_ipos = injector.nominal_body_ipos[torso]
        nominal_inertia = sim.model.body_inertia[torso].copy()

        # Live apply must not reset pose, velocity, or simulation time.
        sim.reset(seed=3)
        for _ in range(5):
            sim.step(np.zeros(23, dtype=np.float32))
        qpos = sim.data.qpos.copy()
        qvel = sim.data.qvel.copy()
        sim_time = float(sim.data.time)

        injector.apply("payload_mass_kg", 4.0, 3)
        assert float(sim.model.body_mass.sum()) - nominal_total == pytest.approx(
            4.0, abs=1e-5
        )
        assert sim.model.body_mass[torso] == pytest.approx(
            nominal_mass + 4.0, abs=1e-12
        )
        expected_shift = np.array([0.032, 0.0, 0.048])
        np.testing.assert_allclose(
            sim.model.body_ipos[torso] - nominal_ipos,
            expected_shift,
            rtol=0.0,
            atol=1e-12,
        )
        effective_inertia = sim.model.body_inertia[torso].copy()
        assert np.all(np.isfinite(effective_inertia))
        assert np.all(effective_inertia > 0.0)
        assert np.all(effective_inertia >= nominal_inertia - 1e-12)
        np.testing.assert_array_equal(sim.data.qpos, qpos)
        np.testing.assert_array_equal(sim.data.qvel, qvel)
        assert float(sim.data.time) == sim_time

        # Repeated application must not accumulate mass.
        injector.apply("payload_mass_kg", 4.0, 3)
        assert float(sim.model.body_mass.sum()) - nominal_total == pytest.approx(
            4.0, abs=1e-5
        )

        injector.clear_disturbances()
        np.testing.assert_array_equal(
            sim.model.body_mass, injector.nominal_body_mass
        )
        np.testing.assert_array_equal(
            sim.model.body_ipos, injector.nominal_body_ipos
        )
        np.testing.assert_array_equal(
            sim.model.body_inertia, injector._nominal_body_inertia
        )
        np.testing.assert_array_equal(sim.data.qpos, qpos)
        assert float(sim.model.body_mass.sum()) == pytest.approx(
            nominal_total, abs=1e-12
        )
    finally:
        injector.clear_disturbances()


# ---------------------------------------------------------------------------
# Test 4: deterministic push injection
# ---------------------------------------------------------------------------
def test_04_deterministic_push_injection(
    config: DisturbanceConfig,
) -> None:
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, config)
    try:
        sim.reset(seed=11)
        injector.apply("push_impulse_mps", 0.8, 7)
        sim.data.time = 0.999
        before = sim.data.qvel.copy()
        assert injector.before_physics_substep() is False
        np.testing.assert_array_equal(sim.data.qvel, before)

        sim.data.time = 1.0
        assert injector.before_physics_substep() is True
        delta = sim.data.qvel[0:2] - before[0:2]
        assert np.linalg.norm(delta) == pytest.approx(0.8, abs=1e-12)
        assert sim.data.qvel[2] == before[2]
        np.testing.assert_array_equal(sim.data.qvel[3:6], before[3:6])
        assert len(injector.push_events) == 1
        event = injector.push_events[0]
        assert event["scheduled_time_sec"] == pytest.approx(1.0)
        assert event["applied_time_sec"] == pytest.approx(1.0)
        assert np.linalg.norm(event["delta_v_mps"]) == pytest.approx(0.8)

        # The same simulation time must not apply the event twice.
        after = sim.data.qvel.copy()
        assert injector.before_physics_substep() is False
        np.testing.assert_array_equal(sim.data.qvel, after)
        assert len(injector.push_events) == 1

        # Same seed => identical direction on an independent simulator.
        sim_second = G1MujocoSim()
        injector_second = DisturbanceInjector(sim_second, config)
        try:
            sim_second.reset(seed=11)
            injector_second.apply("push_impulse_mps", 0.8, 7)
            sim_second.data.time = 1.0
            assert injector_second.before_physics_substep() is True
            np.testing.assert_array_equal(
                sim_second.data.qvel[0:2], sim.data.qvel[0:2]
            )
        finally:
            injector_second.clear_disturbances()

        # Reset restarts the schedule from the new activation time.
        sim.reset(seed=11)
        injector.reset(seed=7)
        injector.apply("push_impulse_mps", 0.8, 7)
        sim.data.time = 1.0
        assert injector.before_physics_substep() is True
        assert injector.push_events[0]["scheduled_time_sec"] == pytest.approx(1.0)

        # Severity zero produces no physical push and consumes no schedule.
        injector.reset(seed=7)
        injector.apply("push_impulse_mps", 0.0, 7)
        sim.reset(seed=11)
        sim.data.time = 1.0
        before_zero = sim.data.qvel.copy()
        assert injector.before_physics_substep() is False
        np.testing.assert_array_equal(sim.data.qvel, before_zero)
        assert injector.push_events == []
    finally:
        injector.clear_disturbances()


# ---------------------------------------------------------------------------
# Test 5: exact actuator latency
# ---------------------------------------------------------------------------
def _delay_sequence(
    injector: DisturbanceInjector, delay_ms: float, substeps: int = 75
) -> np.ndarray:
    injector.apply("actuator_delay_ms", delay_ms, 3)
    applied = np.zeros(substeps, dtype=np.float64)
    for step in range(substeps):
        if step < 20:
            value = 1.0
        elif step < 40:
            value = 2.0
        else:
            value = 3.0
        action = np.full(23, value, dtype=np.float32)
        applied[step] = float(injector.transform_action(action)[0])
    injector.clear_disturbances()
    return applied


def test_05_exact_actuator_latency(config: DisturbanceConfig) -> None:
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, config)
    try:
        # Zero delay is a pass-through.
        injector.apply("actuator_delay_ms", 0.0, 3)
        action = np.full(23, 0.25, dtype=np.float32)
        np.testing.assert_array_equal(injector.transform_action(action), action)
        injector.clear_disturbances()
        np.testing.assert_array_equal(injector.transform_action(action), action)

        sequence_20 = _delay_sequence(injector, 20.0)
        assert np.all(sequence_20[:20] == 0.0)
        assert np.all(sequence_20[20:40] == 1.0)
        assert np.all(sequence_20[40:60] == 2.0)
        assert np.all(sequence_20[60:75] == 3.0)

        sequence_25 = _delay_sequence(injector, 25.0)
        assert np.all(sequence_25[:25] == 0.0)
        assert np.all(sequence_25[25:45] == 1.0)
        assert np.all(sequence_25[45:65] == 2.0)
        assert np.all(sequence_25[65:75] == 3.0)

        sequence_7 = _delay_sequence(injector, 7.0)
        assert np.all(sequence_7[:7] == 0.0)
        assert np.all(sequence_7[7:27] == 1.0)
        assert np.all(sequence_7[27:47] == 2.0)
        assert np.all(sequence_7[47:75] == 3.0)

        # Simulator integration: PD uses the delayed action while the
        # observation contract keeps the requested action in prev_action.
        sim.reset(seed=5)
        injector.apply("actuator_delay_ms", 20.0, 3)
        requested = np.full(23, 0.5, dtype=np.float32)
        sim.step(requested)
        assert np.all(injector.last_applied_action == 0.0)
        np.testing.assert_array_equal(injector.last_requested_action, requested)
        np.testing.assert_array_equal(sim.prev_action, requested)
        sim.step(requested)
        np.testing.assert_array_equal(injector.last_applied_action, requested)
        np.testing.assert_array_equal(sim.prev_action, requested)

        # Clear removes all queued actions and restores pass-through.
        injector.clear_disturbances()
        np.testing.assert_array_equal(
            injector.transform_action(requested), requested
        )
        assert injector.last_applied_action is not None
    finally:
        injector.clear_disturbances()


# ---------------------------------------------------------------------------
# Test 6: observation noise correctness
# ---------------------------------------------------------------------------
def test_06_observation_noise_correctness(
    config: DisturbanceConfig,
) -> None:
    contract = load_contract()
    base_std = dict(
        config.axis("obs_noise_scale").mapping["base_std"]
    )
    observation = np.linspace(-1.0, 1.0, contract.obs_dim, dtype=np.float32)
    original = observation.copy()

    expected_mask = np.zeros(contract.obs_dim, dtype=bool)
    expected_mask[0:3] = True
    expected_mask[3:6] = True
    expected_mask[9:32] = True
    expected_mask[32:55] = True
    assert np.count_nonzero(expected_mask) == 52
    slices = contract.observation_slices
    assert slices["base_ang_vel"] == slice(0, 3)
    assert slices["projected_gravity"] == slice(3, 6)
    assert slices["dof_pos"] == slice(9, 32)
    assert slices["dof_vel"] == slice(32, 55)

    noise = ObservationNoiseModel(
        contract, base_std, seed=42, severity=1.0
    )
    np.testing.assert_array_equal(noise.sensor_mask, expected_mask)
    assert noise.sensor_dim == 52
    noisy = noise.transform(observation)
    np.testing.assert_array_equal(observation, original)
    changed = np.flatnonzero(noisy != observation)
    assert set(changed.tolist()) == set(np.flatnonzero(expected_mask).tolist())
    np.testing.assert_array_equal(noisy[6:9], observation[6:9])
    np.testing.assert_array_equal(noisy[55:78], observation[55:78])
    np.testing.assert_array_equal(
        noisy[~expected_mask], observation[~expected_mask]
    )

    same_seed = ObservationNoiseModel(
        contract, base_std, seed=42, severity=1.0
    )
    different_seed = ObservationNoiseModel(
        contract, base_std, seed=43, severity=1.0
    )
    np.testing.assert_array_equal(same_seed.transform(observation), noisy)
    assert not np.array_equal(
        different_seed.transform(observation), noisy
    )

    # Zero severity returns a copy without consuming RNG state.
    zero = ObservationNoiseModel(contract, base_std, seed=42, severity=0.0)
    for _ in range(5):
        zero_out = zero.transform(observation)
        np.testing.assert_array_equal(zero_out, observation)
    assert zero.steps_applied == 0
    zero.configure(1.0, 42)
    after_zero = zero.transform(observation)
    fresh = ObservationNoiseModel(contract, base_std, seed=42, severity=1.0)
    np.testing.assert_array_equal(after_zero, fresh.transform(observation))

    # Sample statistics over a large deterministic draw.
    statistics_model = ObservationNoiseModel(
        contract, base_std, seed=7, severity=2.0
    )
    samples = []
    for _ in range(3000):
        samples.append(
            statistics_model.transform(np.zeros(contract.obs_dim)).copy()
        )
    sample_array = np.asarray(samples, dtype=np.float64)
    for term, std_name in (
        ("base_ang_vel", "ang_vel_std"),
        ("projected_gravity", "gravity_std"),
        ("dof_pos", "dof_pos_std"),
        ("dof_vel", "dof_vel_std"),
    ):
        section = slices[term]
        expected_std = 2.0 * float(base_std[std_name])
        measured_std = np.std(
            sample_array[:, section], axis=0, dtype=np.float64
        )
        measured_mean = np.mean(
            sample_array[:, section], axis=0, dtype=np.float64
        )
        np.testing.assert_allclose(
            measured_std, expected_std, rtol=0.12, atol=1e-4
        )
        assert np.all(np.abs(measured_mean) <= 0.06 * expected_std)

    # The injector uses the same shared transformation.
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, config)
    try:
        injector.apply("obs_noise_scale", 1.0, 42)
        injector_noisy = injector.transform_observation(observation)
        reference_model = ObservationNoiseModel(
            contract, base_std, seed=42, severity=1.0
        )
        reference = reference_model.transform(observation)
        np.testing.assert_array_equal(injector_noisy, reference)
        np.testing.assert_array_equal(
            injector.last_observation_noise_draw,
            reference_model.last_draw,
        )
    finally:
        injector.clear_disturbances()


# ---------------------------------------------------------------------------
# Test 7: PD gain degradation
# ---------------------------------------------------------------------------
def test_07_pd_gain_degradation(config: DisturbanceConfig) -> None:
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, config)
    try:
        nominal_kp = np.array(
            [joint.kp for joint in sim.contract.joints], dtype=np.float64
        )
        nominal_kd = np.array(
            [joint.kd for joint in sim.contract.joints], dtype=np.float64
        )
        nominal_limits = np.array(
            [joint.tau_limit for joint in sim.contract.joints],
            dtype=np.float64,
        )
        injector.apply("pd_kp_kd_drop", 0.3, 3)
        np.testing.assert_allclose(
            injector.effective_kp, 0.7 * nominal_kp, rtol=0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            injector.effective_kd, 0.85 * nominal_kd, rtol=0.0, atol=1e-12
        )
        np.testing.assert_array_equal(
            np.array([joint.kp for joint in sim.contract.joints]),
            nominal_kp,
        )
        np.testing.assert_array_equal(
            np.array([joint.kd for joint in sim.contract.joints]),
            nominal_kd,
        )

        q = np.linspace(-0.15, 0.15, 23)
        dq = np.linspace(-0.8, 0.8, 23)
        action = np.linspace(-1.0, 1.0, 23).astype(np.float32)
        torque = injector.compute_torque(q, dq, action)
        target = sim.contract.q_default + sim.contract.action_scale * action
        manual = (
            0.7 * nominal_kp * (target - q)
            - 0.85 * nominal_kd * dq
        )
        manual = np.clip(manual, -nominal_limits, nominal_limits).astype(
            np.float32
        )
        np.testing.assert_allclose(torque, manual, rtol=0.0, atol=1e-5)

        saturated = injector.compute_torque(
            np.zeros(23),
            np.zeros(23),
            np.full(23, 1000.0, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.abs(saturated), nominal_limits.astype(np.float32)
        )

        injector.clear_disturbances()
        np.testing.assert_array_equal(injector.effective_kp, nominal_kp)
        np.testing.assert_array_equal(injector.effective_kd, nominal_kd)
    finally:
        injector.clear_disturbances()


# ---------------------------------------------------------------------------
# Test 8: solver timestep and decimation
# ---------------------------------------------------------------------------
def test_08_solver_timestep_and_decimation(
    config: DisturbanceConfig,
) -> None:
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, config)
    try:
        nominal_timestep = float(sim.model.opt.timestep)
        nominal_iterations = int(sim.model.opt.iterations)
        nominal_impratio = float(sim.model.opt.impratio)
        nominal_decimation = int(sim.contract.decimation)

        injector.apply("solver_dt_scale", 1.0, 5)
        parameters = injector.get_active_disturbance()[
            "effective_parameters"
        ]
        assert parameters["requested_timestep_sec"] == pytest.approx(0.002)
        assert parameters["effective_timestep_sec"] == pytest.approx(0.002)
        assert parameters["effective_decimation"] == 10
        assert sim.model.opt.timestep == pytest.approx(0.002, abs=1e-15)
        assert int(sim.model.opt.iterations) == 33
        assert float(sim.model.opt.impratio) == pytest.approx(8.0)
        assert injector.effective_decimation == 10
        assert (
            sim.model.opt.timestep * injector.effective_decimation
            == pytest.approx(0.02, abs=1e-12)
        )
        sim.reset()
        sim.step(np.zeros(23, dtype=np.float32))
        assert float(sim.data.time) == pytest.approx(0.02, abs=1e-12)

        injector.apply("solver_dt_scale", 4.0, 5)
        parameters = injector.get_active_disturbance()[
            "effective_parameters"
        ]
        assert parameters["requested_timestep_sec"] == pytest.approx(0.005)
        assert parameters["effective_timestep_sec"] == pytest.approx(0.005)
        assert parameters["effective_decimation"] == 4
        assert int(sim.model.opt.iterations) == 11
        assert float(sim.model.opt.impratio) == pytest.approx(2.0)

        injector.apply("solver_dt_scale", 0.5, 5)
        assert injector.effective_decimation == 13
        assert injector.effective_timestep == pytest.approx(0.02 / 13.0)
        assert int(sim.model.opt.iterations) == 50
        assert float(sim.model.opt.impratio) == pytest.approx(9.0)
        assert (
            injector.effective_timestep * injector.effective_decimation
            == pytest.approx(0.02, abs=1e-12)
        )

        injector.apply("solver_dt_scale", 0.0, 5)
        assert injector.is_noop is True
        assert injector.effective_decimation == nominal_decimation
        assert float(sim.model.opt.timestep) == nominal_timestep
        assert int(sim.model.opt.iterations) == nominal_iterations
        assert float(sim.model.opt.impratio) == nominal_impratio

        injector.apply("solver_dt_scale", 1.0, 5)
        injector.clear_disturbances()
        assert float(sim.model.opt.timestep) == nominal_timestep
        assert int(sim.model.opt.iterations) == nominal_iterations
        assert float(sim.model.opt.impratio) == nominal_impratio
        assert injector.effective_decimation == nominal_decimation
    finally:
        injector.clear_disturbances()


# ---------------------------------------------------------------------------
# Test 9: zero-severity invariance
# ---------------------------------------------------------------------------
def test_09_zero_severity_invariance(config: DisturbanceConfig) -> None:
    command = np.array([0.2, 0.1, 0.1], dtype=np.float64)
    reference = G1MujocoSim()
    disturbed = G1MujocoSim()
    injector = DisturbanceInjector(disturbed, config)
    try:
        for axis_name in CANONICAL_AXES:
            reference.reset(seed=7)
            disturbed.reset(seed=7)
            injector.reset(seed=7)
            injector.apply(axis_name, 0.0, 7)
            assert injector.is_noop is True
            for step in range(20):
                action = (
                    0.2 * np.sin(0.1 * step + np.arange(23))
                ).astype(np.float32)
                ref_obs = reference.get_observation(command)
                ref_state = reference.step(action)
                disturbed_obs = injector.transform_observation(
                    disturbed.get_observation(command)
                )
                disturbed_state = disturbed.step(action)
                np.testing.assert_array_equal(ref_obs, disturbed_obs)
                np.testing.assert_array_equal(
                    reference.data.qpos, disturbed.data.qpos
                )
                np.testing.assert_array_equal(
                    reference.data.qvel, disturbed.data.qvel
                )
                np.testing.assert_array_equal(
                    ref_state.applied_torque,
                    disturbed_state.applied_torque,
                )
            injector.clear_disturbances()

        report = verify_sim2sim_parity(
            ARTIFACTS / "full_dr_seed101.onnx",
            GOLDEN / "full_dr_seed101_trace.npz",
            atol=1e-5,
        )
        assert report.passed, report.failure_reason
        assert report.max_teacher_obs_err == 0.0
        assert report.max_rollout_obs_err < 1e-5
        assert report.max_rollout_action_err < 1e-5
    finally:
        injector.clear_disturbances()


# ---------------------------------------------------------------------------
# Test 10: deterministic disturbed-episode evaluation
# ---------------------------------------------------------------------------
class _NaNRunner:
    sidecar = None

    def predict(self, observation: np.ndarray) -> np.ndarray:
        return np.full(23, np.nan, dtype=np.float32)


class _RaisingRunner:
    sidecar = None

    def predict(self, observation: np.ndarray) -> np.ndarray:
        raise RuntimeError("synthetic inference failure")


def _assert_nominal_model(sim: G1MujocoSim, injector: DisturbanceInjector) -> None:
    np.testing.assert_array_equal(
        sim.model.geom_friction, injector.nominal_geom_friction
    )
    np.testing.assert_array_equal(
        sim.model.body_mass, injector.nominal_body_mass
    )
    np.testing.assert_array_equal(
        sim.model.body_ipos, injector.nominal_body_ipos
    )
    assert float(sim.model.opt.timestep) == 0.001
    assert int(sim.model.opt.iterations) == 100
    assert float(sim.model.opt.impratio) == 10.0
    assert injector.get_active_disturbance()["active"] is False


def test_10_deterministic_disturbed_episode(
    config: DisturbanceConfig,
) -> None:
    runner = OnnxPolicyRunner(ARTIFACTS / "full_dr_seed101.onnx")
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, config)
    try:
        kwargs = dict(
            duration_sec=1.0,
            seed=42,
            capture_trace=True,
        )
        first = run_disturbed_episode(
            sim,
            runner,
            "obs_noise_scale",
            1.0,
            [0.2, 0.0, 0.0],
            **kwargs,
        )
        second = run_disturbed_episode(
            sim,
            runner,
            "obs_noise_scale",
            1.0,
            [0.2, 0.0, 0.0],
            **kwargs,
        )
        assert first.to_dict() == second.to_dict()
        assert first.trajectory_sha256 == second.trajectory_sha256
        assert first.trace is not None and second.trace is not None
        for key in first.trace:
            np.testing.assert_array_equal(first.trace[key], second.trace[key])
        assert first.termination_reason in ("completed", "fall")
        if first.termination_reason == "completed":
            assert first.num_control_steps == 50
            assert first.survival_time_sec == pytest.approx(
                first.simulated_duration_sec, abs=1e-12
            )
        else:
            assert first.is_fallen is True
            assert first.survival_time_sec <= 1.0 + 0.02 + 1e-12
        for metric in (first.vx_rmse, first.vy_rmse, first.wz_rmse):
            assert metric is not None and math.isfinite(metric)
        assert first.mean_torque_norm is not None
        assert math.isfinite(first.mean_torque_norm)

        nan_result = run_disturbed_episode(
            sim,
            _NaNRunner(),
            "friction_scale",
            0.5,
            [0.0, 0.0, 0.0],
            duration_sec=1.0,
            seed=1,
        )
        assert nan_result.termination_reason == "numerical_failure"
        assert nan_result.numerical_failure is True
        assert nan_result.failure_category == "numerical"
        assert nan_result.survived is False
        assert nan_result.num_control_steps == 0
        assert nan_result.vx_rmse is None
        _assert_nominal_model(sim, injector)

        inference_result = run_disturbed_episode(
            sim,
            _RaisingRunner(),
            "friction_scale",
            0.5,
            [0.0, 0.0, 0.0],
            duration_sec=1.0,
            seed=1,
        )
        assert inference_result.termination_reason == "inference_error"
        assert inference_result.numerical_failure is False
        assert inference_result.failure_category == "inference"
        assert inference_result.survived is False
        _assert_nominal_model(sim, injector)

        qpos = sim.home_qpos
        qpos[2] = 0.20
        fall_result = run_disturbed_episode(
            sim,
            runner,
            "friction_scale",
            0.5,
            [0.0, 0.0, 0.0],
            duration_sec=1.0,
            seed=1,
            initial_qpos_override=qpos,
        )
        assert fall_result.termination_reason == "fall"
        assert fall_result.is_fallen is True
        assert fall_result.survived is False
        assert fall_result.num_control_steps == 0
        assert fall_result.survival_time_sec == 0.0
        _assert_nominal_model(sim, injector)
    finally:
        injector.clear_disturbances()


# ---------------------------------------------------------------------------
# Test 11: cross-policy evaluation fairness
# ---------------------------------------------------------------------------
def test_11_cross_policy_evaluation_fairness(
    config: DisturbanceConfig,
) -> None:
    full_runner = OnnxPolicyRunner(ARTIFACTS / "full_dr_seed101.onnx")
    loo_runner = OnnxPolicyRunner(ARTIFACTS / "loo_no_push_seed101.onnx")
    hashes_before = _policy_hashes()

    def run_one(runner, axis_name, severity, duration, capture):
        sim = G1MujocoSim()
        injector = DisturbanceInjector(sim, config)
        try:
            result = run_disturbed_episode(
                sim,
                runner,
                axis_name,
                severity,
                [0.3, 0.0, 0.0],
                duration_sec=duration,
                seed=42,
                capture_trace=capture,
            )
            assert injector.get_active_disturbance()["active"] is False
            np.testing.assert_array_equal(
                sim.model.geom_friction, injector.nominal_geom_friction
            )
            assert injector.get_active_disturbance()["active"] is False
            return result
        finally:
            injector.clear_disturbances()

    def run_pair(order, axis_name, severity, duration, capture):
        results = {}
        for runner in order:
            results[runner.sidecar.variant_name] = run_one(
                runner, axis_name, severity, duration, capture
            )
        return results

    push_a = run_pair(
        [full_runner, loo_runner], "push_impulse_mps", 0.3, 2.0, False
    )
    push_b = run_pair(
        [loo_runner, full_runner], "push_impulse_mps", 0.3, 2.0, False
    )
    for variant in ("full_dr", "loo_no_push"):
        assert push_a[variant].to_dict() == push_b[variant].to_dict()
        assert (
            push_a[variant].trajectory_sha256
            == push_b[variant].trajectory_sha256
        )

    common_push_events = min(
        len(push_a["full_dr"].push_events),
        len(push_a["loo_no_push"].push_events),
    )
    for index in range(common_push_events):
        full_event = push_a["full_dr"].push_events[index]
        loo_event = push_a["loo_no_push"].push_events[index]
        assert full_event["scheduled_time_sec"] == loo_event["scheduled_time_sec"]
        assert full_event["applied_time_sec"] == loo_event["applied_time_sec"]
        np.testing.assert_array_equal(
            full_event["direction_xy"], loo_event["direction_xy"]
        )
        np.testing.assert_array_equal(
            full_event["delta_v_mps"], loo_event["delta_v_mps"]
        )

    noise_a = run_pair(
        [full_runner, loo_runner], "obs_noise_scale", 1.0, 1.0, True
    )
    noise_b = run_pair(
        [loo_runner, full_runner], "obs_noise_scale", 1.0, 1.0, True
    )
    for variant in ("full_dr", "loo_no_push"):
        assert noise_a[variant].to_dict() == noise_b[variant].to_dict()
        assert (
            noise_a[variant].trajectory_sha256
            == noise_b[variant].trajectory_sha256
        )

    full_draws = noise_a["full_dr"].trace["noise_draws"]
    loo_draws = noise_a["loo_no_push"].trace["noise_draws"]
    common_steps = min(len(full_draws), len(loo_draws))
    assert common_steps > 0
    np.testing.assert_array_equal(
        full_draws[:common_steps], loo_draws[:common_steps]
    )

    for result in (
        push_a["full_dr"],
        push_a["loo_no_push"],
        noise_a["full_dr"],
        noise_a["loo_no_push"],
    ):
        assert result.survival_time_sec <= result.duration_sec + 0.02 + 1e-12
        assert result.num_control_steps >= 0
        assert result.survived in (True, False)

    assert _policy_hashes() == hashes_before


# ---------------------------------------------------------------------------
# Test 12: live ROS 2 disturbance integration
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def ros_context():
    import rclpy

    if not rclpy.ok():
        rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


class _RosDisturbanceHarness:
    def __init__(self) -> None:
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from sensor_msgs.msg import Imu, JointState
        from std_msgs.msg import Float64MultiArray, String

        from g1_sim2sim.ros_nodes.disturbance_injector_node import (
            DisturbanceInjectorNode,
        )
        from g1_sim2sim.ros_nodes.mujoco_sim_node import MujocoSimNode
        from g1_sim2sim.ros_nodes.onnx_policy_node import OnnxPolicyNode

        assert rclpy.ok()
        self.received: dict[str, object] = {}
        self.executor = SingleThreadedExecutor()
        self.probe = Node(
            f"g1_disturbance_probe_{uuid.uuid4().hex[:8]}"
        )
        self.sim = MujocoSimNode(
            enable_timer=False, enable_disturbances=True
        )
        self.policy = OnnxPolicyNode(
            onnx_path=ARTIFACTS / "full_dr_seed101.onnx",
            enable_timer=False,
            enable_disturbances=True,
        )
        self.controller = DisturbanceInjectorNode(enable_timer=False)

        for node in (self.sim, self.policy, self.controller, self.probe):
            self.executor.add_node(node)

        self.probe.create_subscription(
            String,
            "/g1/active_disturbance",
            lambda msg: self.received.__setitem__("active", msg),
            10,
        )
        self.probe.create_subscription(
            String,
            "/g1/physics_disturbance_state",
            lambda msg: self.received.__setitem__("physics_state", msg),
            10,
        )
        self.probe.create_subscription(
            String,
            "/g1/obs_noise_state",
            lambda msg: self.received.__setitem__("obs_noise_state", msg),
            10,
        )
        self.probe.create_subscription(
            Float64MultiArray,
            "/g1/policy_obs",
            lambda msg: self.received.__setitem__("policy_obs", msg),
            10,
        )
        self.probe.create_subscription(
            Float64MultiArray,
            "/g1/joint_cmd",
            lambda msg: self.received.__setitem__("joint_cmd", msg),
            10,
        )
        self.disturbance_pub = self.probe.create_publisher(
            String, "/g1/disturbance_cmd", 10
        )
        self.cmd_pub = self.probe.create_publisher(Twist, "/cmd_vel", 10)
        self.joint_pub = self.probe.create_publisher(
            JointState, "/g1/joint_states", 10
        )
        self.imu_pub = self.probe.create_publisher(Imu, "/g1/imu", 10)
        self.spin_for(0.35)

    def spin_for(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.01)

    def send_raw_command(self, raw: str, *, settle: float = 0.35) -> None:
        from std_msgs.msg import String

        self.disturbance_pub.publish(String(data=raw))
        self.spin_for(settle)

    def send_command(self, payload: dict, *, settle: float = 0.35) -> None:
        self.send_raw_command(json.dumps(payload), settle=settle)

    def last_active(self) -> dict:
        message = self.received.get("active")
        assert message is not None, "no /g1/active_disturbance message received"
        return json.loads(message.data)

    def publish_policy_inputs(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        *,
        stamp_ns: int = 0,
        quat_wxyz: np.ndarray | None = None,
        ang_vel: np.ndarray | None = None,
    ) -> None:
        from sensor_msgs.msg import Imu, JointState

        stamp = int(stamp_ns)
        joint_state = JointState()
        joint_state.header.stamp.sec = stamp // 1_000_000_000
        joint_state.header.stamp.nanosec = stamp % 1_000_000_000
        joint_state.name = list(self.policy.contract.joint_names)
        joint_state.position = [float(value) for value in q]
        joint_state.velocity = [float(value) for value in dq]
        self.joint_pub.publish(joint_state)

        quat = (
            np.array([1.0, 0.0, 0.0, 0.0])
            if quat_wxyz is None
            else np.asarray(quat_wxyz, dtype=np.float64)
        )
        omega = (
            np.zeros(3)
            if ang_vel is None
            else np.asarray(ang_vel, dtype=np.float64)
        )
        imu = Imu()
        imu.header.stamp.sec = stamp // 1_000_000_000
        imu.header.stamp.nanosec = stamp % 1_000_000_000
        imu.orientation.w = float(quat[0])
        imu.orientation.x = float(quat[1])
        imu.orientation.y = float(quat[2])
        imu.orientation.z = float(quat[3])
        imu.angular_velocity.x = float(omega[0])
        imu.angular_velocity.y = float(omega[1])
        imu.angular_velocity.z = float(omega[2])
        self.imu_pub.publish(imu)
        self.spin_for(0.15)

    def publish_cmd(self, vx: float, vy: float, wz: float) -> None:
        from geometry_msgs.msg import Twist

        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        self.cmd_pub.publish(msg)
        self.spin_for(0.1)

    def close(self) -> None:
        for node in (self.sim, self.policy, self.controller, self.probe):
            self.executor.remove_node(node)
        self.executor.shutdown()
        for node in (self.sim, self.policy, self.controller, self.probe):
            node.destroy_node()


def test_12_live_ros2_disturbance_integration() -> None:
    from std_srvs.srv import Trigger

    harness = _RosDisturbanceHarness()
    try:
        injector = harness.sim.injector
        assert injector is not None
        nominal_friction = injector.nominal_geom_friction.copy()
        friction_ids = list(injector.friction_geom_ids)

        harness.send_command(
            {"axis": "friction_scale", "severity": 0.4, "seed": 101}
        )
        assert injector.active_axis == "friction_scale"
        np.testing.assert_allclose(
            harness.sim.sim.model.geom_friction[friction_ids, 0],
            nominal_friction[friction_ids, 0] * 0.6,
            rtol=0.0,
            atol=1e-12,
        )
        active = harness.last_active()
        assert active["active"] is True
        assert active["status"] == "applied"
        assert active["applied"] is True
        assert active["axis"] == "friction_scale"
        assert active["severity"] == pytest.approx(0.4)
        assert active["effective_parameters"]["friction_multiplier"] == pytest.approx(
            0.6
        )
        assert harness.policy.noise_active is False
        applied_friction = harness.sim.sim.model.geom_friction.copy()
        revision = active["revision"]

        harness.send_raw_command("{not valid json", settle=0.25)
        np.testing.assert_array_equal(
            harness.sim.sim.model.geom_friction, applied_friction
        )
        assert harness.last_active()["revision"] == revision
        assert harness.last_active()["last_error"] is not None

        harness.send_command(
            {"axis": "friction_scale", "severity": 2.0, "seed": 101},
            settle=0.25,
        )
        np.testing.assert_array_equal(
            harness.sim.sim.model.geom_friction, applied_friction
        )
        assert harness.last_active()["revision"] == revision

        harness.send_command(
            {"axis": "obs_noise_scale", "severity": 1.0, "seed": 101}
        )
        assert injector.active_axis is None
        np.testing.assert_array_equal(
            harness.sim.sim.model.geom_friction, nominal_friction
        )
        assert harness.policy.noise_active is True
        active = harness.last_active()
        assert active["active"] is True
        assert active["applied"] is True
        assert active["axis"] == "obs_noise_scale"
        assert active["effective_parameters"]["noise_scale"] == pytest.approx(
            1.0
        )

        harness.policy.prev_action = np.zeros(23, dtype=np.float32)
        q = np.linspace(-0.05, 0.05, 23)
        dq = np.zeros(23)
        harness.publish_policy_inputs(q, dq)
        noise_steps_before = harness.policy._noise.steps_applied
        action = harness.policy.step_once()
        assert action is not None
        assert action.shape == (23,)
        assert (
            harness.policy._noise.steps_applied
            == noise_steps_before + 1
        )
        previous_action = harness.policy.prev_action.copy()
        previous_stamp = harness.policy._last_processed_stamp
        harness.policy._on_timer()
        assert (
            harness.policy._noise.steps_applied
            == noise_steps_before + 1
        )
        np.testing.assert_array_equal(
            harness.policy.prev_action, previous_action
        )
        assert harness.policy._last_processed_stamp == previous_stamp
        harness.spin_for(0.1)
        noisy = np.asarray(
            harness.received["policy_obs"].data, dtype=np.float32
        )
        assert noisy.shape == (78,)
        clean = assemble_observation(
            np.zeros(3),
            np.array([0.0, 0.0, -1.0]),
            np.zeros(3),
            q,
            dq,
            np.zeros(23),
            contract=harness.policy.contract,
        )
        np.testing.assert_array_equal(noisy[6:9], clean[6:9])
        np.testing.assert_array_equal(noisy[55:78], clean[55:78])
        mask = harness.policy._noise.sensor_mask
        assert np.any(noisy[mask] != clean[mask])
        np.testing.assert_array_equal(noisy[~mask], clean[~mask])

        # Advance simulation time, process the policy stamp, then reset the
        # simulator without resetting the policy first. The timestamp rewind
        # must clear stale caches and allow inference to resume.
        for _ in range(3):
            harness.sim.step_once()
        harness.spin_for(0.2)
        assert harness.policy.step_once() is not None
        assert harness.policy._last_processed_stamp == 60_000_000
        assert np.any(harness.policy.prev_action != 0.0)

        harness.send_command(
            {"axis": "friction_scale", "severity": 0.3, "seed": 101}
        )
        response = harness.sim._on_reset_sim(
            Trigger.Request(), Trigger.Response()
        )
        assert response.success is True
        harness.spin_for(0.35)
        assert np.all(harness.policy.prev_action == 0.0)
        assert harness.policy._last_processed_stamp is None
        assert harness.policy.noise_active is False
        assert injector.get_active_disturbance()["active"] is False
        resumed = harness.policy.step_once()
        assert resumed is not None and resumed.shape == (23,)
        harness.spin_for(0.25)
        active = harness.last_active()
        assert active["active"] is False

        response = harness.policy._on_reset_policy(
            Trigger.Request(), Trigger.Response()
        )
        assert response.success is True
        assert np.all(harness.policy.prev_action == 0.0)
        assert harness.policy._joint_stamp is None
        assert harness.policy._imu_stamp is None

        harness.send_command({"command": "clear"})
        assert injector.active_axis is None
        assert harness.policy.noise_active is False
        np.testing.assert_array_equal(
            harness.sim.sim.model.geom_friction, nominal_friction
        )
        active = harness.last_active()
        assert active["active"] is False
        assert active["applied"] is True
        assert active["status"] == "applied"

        # Inference and cmd_vel handling still work after the reset/clear.
        harness.publish_cmd(0.3, 0.0, 0.0)
        harness.publish_policy_inputs(
            np.zeros(23), np.zeros(23), stamp_ns=20_000_000
        )
        harness.policy._on_timer()
        assert harness.policy._last_processed_stamp == 20_000_000
        harness.spin_for(0.1)
        observation = np.asarray(
            harness.received["policy_obs"].data, dtype=np.float32
        )
        assert observation.shape == (78,)
        assert observation[6] == pytest.approx(0.6, abs=1e-6)
        joint_cmd = np.asarray(
            harness.received["joint_cmd"].data, dtype=np.float32
        )
        assert joint_cmd.shape == (23,)
    finally:
        harness.close()
