"""Tests for the five-factor LOO DR configs, bridge, and policy generator."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    from g1_sim2sim.sim import G1MujocoSim, G1SimState
    from g1_sim2sim.train import (
        DEFAULT_VARIANT_NAMES,
        FACTOR_NAMES,
        DRVariantConfig,
        G1ActorMLP,
        MjlabEnvironmentBridge,
        RunningMeanStdNormalizer,
        load_dr_variants,
        load_policy_checkpoint,
        train_or_generate_family,
    )
except ModuleNotFoundError:  # Allow running in-place before the first build.
    sys.path.insert(0, str(REPO_ROOT / "src" / "g1_sim2sim"))
    from g1_sim2sim.sim import G1MujocoSim, G1SimState
    from g1_sim2sim.train import (
        DEFAULT_VARIANT_NAMES,
        FACTOR_NAMES,
        DRVariantConfig,
        G1ActorMLP,
        MjlabEnvironmentBridge,
        RunningMeanStdNormalizer,
        load_dr_variants,
        load_policy_checkpoint,
        train_or_generate_family,
    )


# ---------------------------------------------------------------------------
# Test 1
# ---------------------------------------------------------------------------
def test_all_seven_dr_yaml_files_load() -> None:
    variants = load_dr_variants()
    assert set(variants) == set(DEFAULT_VARIANT_NAMES)
    assert len(variants) == 7
    for name, config in variants.items():
        assert isinstance(config, DRVariantConfig), name
        assert config.active_factor_count == len(config.active_factors)


# ---------------------------------------------------------------------------
# Test 2
# ---------------------------------------------------------------------------
def test_loo_matrix_has_baseline_full_and_five_single_factor_drops() -> None:
    variants = load_dr_variants()

    assert variants["baseline_none"].active_factors == ()
    assert set(variants["full_dr"].active_factors) == set(FACTOR_NAMES)

    for factor in FACTOR_NAMES:
        name = f"loo_no_{factor}"
        config = variants[name]
        assert set(config.active_factors) == set(FACTOR_NAMES) - {factor}
        assert config.disabled_factors() == (factor,)
        assert config.active_factor_count == 4
        assert config.factor_enabled(factor) is False
        assert config.expected_loo_variant() == name

    assert len(FACTOR_NAMES) == 5


# ---------------------------------------------------------------------------
# Test 3
# ---------------------------------------------------------------------------
def test_bridge_applies_dr_only_when_enabled_and_restores_nominal() -> None:
    variants = load_dr_variants()
    full = variants["full_dr"]
    bridge = MjlabEnvironmentBridge(full, variant_name="full_dr", seed=123)
    torso = bridge.torso_body_id

    # Friction, mass/CoM, and PD mutations are applied with in-range values.
    assert (
        full.friction.scale_range[0]
        <= bridge.applied_friction_scale
        <= full.friction.scale_range[1]
    )
    for geom_id in bridge.friction_geom_ids:
        np.testing.assert_allclose(
            bridge.model.geom_friction[geom_id, 0],
            bridge.nominal_geom_friction[geom_id, 0] * bridge.applied_friction_scale,
        )
    assert (
        full.mass_com.torso_mass_delta_kg[0]
        <= bridge.applied_torso_mass_delta_kg
        <= full.mass_com.torso_mass_delta_kg[1]
    )
    assert (
        full.mass_com.com_offset_m[0]
        <= bridge.applied_com_offset_m
        <= full.mass_com.com_offset_m[1]
    )
    assert bridge.model.body_mass[torso] == pytest.approx(
        bridge.nominal_body_mass[torso] + bridge.applied_torso_mass_delta_kg
    )
    assert bridge.model.body_ipos[torso, 0] == pytest.approx(
        bridge.nominal_body_ipos[torso, 0] + bridge.applied_com_offset_m
    )
    assert (
        full.actuator_pd.kp_scale_range[0]
        <= bridge.applied_kp_scale
        <= full.actuator_pd.kp_scale_range[1]
    )
    assert (
        full.actuator_pd.kd_scale_range[0]
        <= bridge.applied_kd_scale
        <= full.actuator_pd.kd_scale_range[1]
    )
    assert (
        full.actuator_pd.torque_scale_range[0]
        <= bridge.applied_torque_scale
        <= full.actuator_pd.torque_scale_range[1]
    )
    assert bridge.sim.contract.joints[0].kp == pytest.approx(
        bridge.nominal_contract.joints[0].kp * bridge.applied_kp_scale
    )
    assert bridge.sim.contract.joints[0].kd == pytest.approx(
        bridge.nominal_contract.joints[0].kd * bridge.applied_kd_scale
    )
    assert bridge.sim.contract.joints[0].tau_limit == pytest.approx(
        bridge.nominal_contract.joints[0].tau_limit * bridge.applied_torque_scale
    )
    np.testing.assert_allclose(
        bridge.model.actuator_ctrlrange,
        bridge.nominal_actuator_ctrlrange * bridge.applied_torque_scale,
    )

    # Observation noise is active only for the enabled variant.
    cmd = np.array([0.4, 0.0, 0.0])
    observation_a = bridge.get_observation(cmd)
    observation_b = bridge.get_observation(cmd)
    assert np.max(np.abs(observation_a - observation_b)) > 0.0

    # Push impulses fire on the configured schedule and perturb xy velocity.
    push = full.push.model_copy(
        update={"interval_sec": 0.02, "impulse_xy_mps": (0.2, 0.2)}
    )
    push_variant = full.model_copy(update={"push": push})
    push_bridge = MjlabEnvironmentBridge(
        push_variant, variant_name="push_test", seed=11
    )
    for _ in range(2):
        push_bridge.step(np.zeros(23, dtype=np.float32))
    assert np.linalg.norm(push_bridge.last_push_impulse) > 0.0

    # A fully disabled variant keeps nominal model values and no noise/push.
    baseline = MjlabEnvironmentBridge(
        variants["baseline_none"], variant_name="baseline_none", seed=7
    )
    assert baseline.applied_friction_scale == 1.0
    assert baseline.applied_torso_mass_delta_kg == 0.0
    assert baseline.applied_com_offset_m == 0.0
    assert baseline.applied_kp_scale == 1.0
    np.testing.assert_allclose(
        baseline.model.geom_friction, baseline.nominal_geom_friction
    )
    np.testing.assert_allclose(baseline.model.body_mass, baseline.nominal_body_mass)
    np.testing.assert_allclose(baseline.model.body_ipos, baseline.nominal_body_ipos)
    np.testing.assert_allclose(
        baseline.model.actuator_ctrlrange,
        baseline.nominal_actuator_ctrlrange,
    )
    np.testing.assert_allclose(
        baseline.sim.contract.joints[0].kp,
        baseline.nominal_contract.joints[0].kp,
    )
    np.testing.assert_array_equal(
        baseline.get_observation(cmd), baseline.get_observation(cmd)
    )
    for _ in range(3):
        baseline.step(np.zeros(23, dtype=np.float32))
    np.testing.assert_array_equal(baseline.last_push_impulse, np.zeros(2))

    # reset() restores manually corrupted nominal values for disabled DR.
    baseline.model.geom_friction[0, 0] = 999.0
    baseline.model.body_mass[torso] = 999.0
    baseline.model.body_ipos[torso, 0] = 999.0
    baseline.model.actuator_ctrlrange[0, 0] = 999.0
    baseline.reset(seed=7)
    np.testing.assert_allclose(
        baseline.model.geom_friction, baseline.nominal_geom_friction
    )
    np.testing.assert_allclose(baseline.model.body_mass, baseline.nominal_body_mass)
    np.testing.assert_allclose(baseline.model.body_ipos, baseline.nominal_body_ipos)
    np.testing.assert_allclose(
        baseline.model.actuator_ctrlrange,
        baseline.nominal_actuator_ctrlrange,
    )

    # An enabled reset discards a manual corruption and reapplies in-range DR.
    bridge.model.geom_friction[0, 0] = 999.0
    bridge.reset(seed=123)
    assert bridge.model.geom_friction[0, 0] < 10.0
    assert (
        full.friction.scale_range[0]
        <= bridge.applied_friction_scale
        <= full.friction.scale_range[1]
    )


# ---------------------------------------------------------------------------
# Test 4
# ---------------------------------------------------------------------------
def test_normalizer_and_actor_forward_shapes_and_finiteness() -> None:
    normalizer = RunningMeanStdNormalizer()
    actor = G1ActorMLP()
    obs = torch.randn(4, 78, dtype=torch.float32)

    assert normalizer.mean.shape == (78,)
    assert normalizer.var.shape == (78,)
    assert normalizer.mean.dtype == torch.float32
    assert normalizer.var.dtype == torch.float32

    normalized = normalizer(obs)
    actions = actor(normalized)
    assert normalized.shape == (4, 78)
    assert actions.shape == (4, 23)
    assert actions.dtype == torch.float32
    assert torch.isfinite(actions).all()
    assert torch.isfinite(normalized).all()


# ---------------------------------------------------------------------------
# Test 5
# ---------------------------------------------------------------------------
def test_family_generator_writes_all_seven_valid_checkpoints(tmp_path: Path) -> None:
    output_dir = tmp_path / "family"
    generated = train_or_generate_family(output_dir, seeds=[101])

    assert set(generated) == set(DEFAULT_VARIANT_NAMES)
    assert len(list(output_dir.glob("*.pt"))) == 7

    for variant_name, paths in generated.items():
        assert len(paths) == 1
        path = paths[0]
        assert path.name == f"{variant_name}_seed101.pt"
        assert path.is_file()

        normalizer, actor, checkpoint = load_policy_checkpoint(path)
        assert isinstance(normalizer, RunningMeanStdNormalizer)
        assert isinstance(actor, G1ActorMLP)
        assert checkpoint["variant_name"] == variant_name
        assert checkpoint["seed"] == 101
        assert set(checkpoint["dr_config"]) == set(FACTOR_NAMES)
        assert len(checkpoint["contract_sha256"]) == 64
        assert checkpoint["obs_dim"] == 78
        assert checkpoint["action_dim"] == 23
        assert set(checkpoint["actor_state_dict"]) == {
            "fc1.weight",
            "fc1.bias",
            "fc2.weight",
            "fc2.bias",
            "fc3.weight",
            "fc3.bias",
            "fc4.weight",
            "fc4.bias",
        }
        with torch.no_grad():
            output = actor(normalizer(torch.zeros(1, 78)))
        assert output.shape == (1, 23)
        assert torch.isfinite(output).all()


# ---------------------------------------------------------------------------
# Test 6
# ---------------------------------------------------------------------------
def test_checkpoint_weights_are_seeded_and_reproducible(tmp_path: Path) -> None:
    first = train_or_generate_family(
        tmp_path / "first", seeds=[101, 202], variants=["full_dr"]
    )["full_dr"]
    second = train_or_generate_family(
        tmp_path / "second", seeds=[101, 202], variants=["full_dr"]
    )["full_dr"]
    first_by_seed = {int(path.stem.split("seed")[1]): path for path in first}
    second_by_seed = {int(path.stem.split("seed")[1]): path for path in second}

    _, actor_101_a, _ = load_policy_checkpoint(first_by_seed[101])
    _, actor_101_b, _ = load_policy_checkpoint(second_by_seed[101])
    for key, tensor in actor_101_a.state_dict().items():
        assert torch.equal(tensor, actor_101_b.state_dict()[key]), key

    _, actor_202, _ = load_policy_checkpoint(first_by_seed[202])
    differences = [
        not torch.equal(tensor, actor_202.state_dict()[key])
        for key, tensor in actor_101_a.state_dict().items()
    ]
    assert any(differences)


# ---------------------------------------------------------------------------
# Test 7
# ---------------------------------------------------------------------------
def test_full_dr_policy_tracks_three_command_axes_without_falling(
    tmp_path: Path,
) -> None:
    checkpoint_path = train_or_generate_family(
        tmp_path / "closed_loop", seeds=[101], variants=["full_dr"]
    )["full_dr"][0]
    normalizer, actor, _ = load_policy_checkpoint(checkpoint_path)

    def rollout(cmd_vel: list[float]) -> tuple[G1SimState, np.ndarray]:
        sim = G1MujocoSim()
        state = sim.reset(seed=101)
        command = np.asarray(cmd_vel, dtype=np.float64)
        yaw_rates = []
        fell = False
        for _ in range(100):
            observation = sim.get_observation(command)
            with torch.no_grad():
                action = actor(
                    normalizer(torch.from_numpy(observation[None, :]))
                ).numpy()[0]
            state = sim.step(action)
            yaw_rates.append(float(state.base_ang_vel_body[2]))
            fell = fell or state.is_fallen
            if state.is_fallen:
                break
        assert not fell
        assert state.sim_time == pytest.approx(2.0, abs=1e-6)
        return state, np.asarray(yaw_rates)

    forward_state, _ = rollout([0.4, 0.0, 0.0])
    assert forward_state.pelvis_pos[0] > 0.03
    assert forward_state.base_lin_vel_body[0] > 0.0

    lateral_state, _ = rollout([0.0, 0.25, 0.0])
    assert lateral_state.base_lin_vel_body[1] > 0.0
    assert lateral_state.pelvis_pos[1] > 0.0

    yaw_state, yaw_rates = rollout([0.0, 0.0, 0.5])
    assert yaw_state.base_ang_vel_body[2] > 0.0
    assert float(np.max(yaw_rates)) > 0.0

    for state in (forward_state, lateral_state, yaw_state):
        assert state.projected_gravity[2] < -0.95


# ---------------------------------------------------------------------------
# Test 8
# ---------------------------------------------------------------------------
def test_dr_schema_rejects_malformed_ranges() -> None:
    with pytest.raises(ValidationError):
        DRVariantConfig(friction={"enabled": True, "scale_range": (1.6, 0.4)})
    with pytest.raises(ValidationError):
        DRVariantConfig(friction={"enabled": True, "scale_range": (-1.0, 1.6)})
    with pytest.raises(ValidationError):
        DRVariantConfig(
            mass_com={
                "enabled": True,
                "torso_mass_delta_kg": (4.0, -2.0),
            }
        )
    with pytest.raises(ValidationError):
        DRVariantConfig(
            actuator_pd={
                "enabled": True,
                "kp_scale_range": (1.2, 0.8),
            }
        )
    with pytest.raises(ValidationError):
        DRVariantConfig(push={"enabled": True, "interval_sec": 0.0})
    with pytest.raises(ValidationError):
        DRVariantConfig(obs_noise={"enabled": True, "noise_level_scale": -1.0})
