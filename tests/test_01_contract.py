"""Contract-level tests for the G1 23-DoF sim2sim benchmark.

Run after building and sourcing the workspace:

    colcon build --symlink-install
    source install/setup.bash
    pytest tests/test_01_contract.py -v
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    from g1_sim2sim.contract import (
        G1Contract,
        PolicyMetadataSidecar,
        assemble_observation,
        compute_pd_target_torque,
        compute_projected_gravity,
        load_contract,
        quat_rotate_inverse_wxyz,
    )
except ModuleNotFoundError:  # Allow running in-place before the first build.
    sys.path.insert(0, str(REPO_ROOT / "src" / "g1_sim2sim"))
    from g1_sim2sim.contract import (
        G1Contract,
        PolicyMetadataSidecar,
        assemble_observation,
        compute_pd_target_torque,
        compute_projected_gravity,
        load_contract,
        quat_rotate_inverse_wxyz,
    )


def _package_share(package_name: str, source_directory: Path) -> Path:
    """Prefer the colcon-installed share directory, fall back to the source tree."""
    try:
        from ament_index_python.packages import get_package_share_directory

        installed = Path(get_package_share_directory(package_name))
        if installed.is_dir():
            return installed
    except Exception:
        pass
    return source_directory


G1_DESCRIPTION_SHARE = _package_share(
    "g1_description", REPO_ROOT / "src" / "g1_description"
)
G1_SIM2SIM_SHARE = _package_share("g1_sim2sim", REPO_ROOT / "src" / "g1_sim2sim")
CONTRACT_PATH = G1_SIM2SIM_SHARE / "configs" / "contract" / "g1_23dof_contract.yaml"
SCENE_PATH = G1_DESCRIPTION_SHARE / "mjcf" / "scene.xml"


# ---------------------------------------------------------------------------
# Test 1
# ---------------------------------------------------------------------------
def test_contract_loads_with_strict_23dof_78obs_schema() -> None:
    contract = load_contract(CONTRACT_PATH)

    assert isinstance(contract, G1Contract)
    assert contract.model_name == "unitree_g1_23dof"
    assert contract.num_joints == 23
    assert len(contract.joints) == 23
    assert len(set(contract.joint_names)) == 23
    assert all(joint.kp > 0.0 for joint in contract.joints)
    assert all(joint.kd > 0.0 for joint in contract.joints)
    assert all(joint.tau_limit > 0.0 for joint in contract.joints)
    assert contract.physics_dt == 0.001
    assert contract.decimation == 20
    assert contract.obs_dim == 78
    assert contract.obs_dim == 9 + 3 * contract.num_joints
    assert contract.control_hz == 50.0
    assert contract.action_scale == 0.25

    # The six observation terms must partition the 78-D vector exactly.
    slices = contract.observation_slices
    assert (slices["base_ang_vel"].start, slices["base_ang_vel"].stop) == (0, 3)
    assert (slices["projected_gravity"].start, slices["projected_gravity"].stop) == (
        3,
        6,
    )
    assert (slices["cmd_vel"].start, slices["cmd_vel"].stop) == (6, 9)
    assert (slices["dof_pos"].start, slices["dof_pos"].stop) == (9, 32)
    assert (slices["dof_vel"].start, slices["dof_vel"].stop) == (32, 55)
    assert (slices["prev_action"].start, slices["prev_action"].stop) == (55, 78)
    covered = np.zeros(contract.obs_dim, dtype=np.int8)
    for section in slices.values():
        covered[section] += 1
    assert np.all(covered == 1)


# ---------------------------------------------------------------------------
# Test 2
# ---------------------------------------------------------------------------
def test_mjcf_scene_compiles_and_matches_canonical_joint_order() -> None:
    mujoco = pytest.importorskip("mujoco")
    contract = load_contract(CONTRACT_PATH)

    assert SCENE_PATH.is_file(), f"missing scene: {SCENE_PATH}"
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))

    assert model.nq == 30  # 7 free-joint + 23 hinge qpos
    assert model.nv == 29  # 6 free-joint + 23 hinge dof
    assert model.nu == 23

    joint_names: list[str] = []
    free_joint_count = 0
    for joint_id in range(model.njnt):
        if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
            free_joint_count += 1
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        assert name is not None
        joint_names.append(name)

    actuator_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
        for actuator_id in range(model.nu)
    ]

    assert free_joint_count == 1
    assert joint_names == list(contract.joint_names)
    assert actuator_names == list(contract.joint_names)
    assert len(set(actuator_names)) == 23

    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    assert pelvis_id >= 0
    assert model.body_pos[pelvis_id, 2] == pytest.approx(0.78)
    assert model.body_subtreemass[pelvis_id] == pytest.approx(35.0, abs=0.25)

    # Required IMU sensors exist and have the expected MuJoCo sensor types.
    expected_sensors = {
        "imu_quat": mujoco.mjtSensor.mjSENS_FRAMEQUAT,
        "imu_gyro": mujoco.mjtSensor.mjSENS_GYRO,
        "imu_accel": mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        "imu_linvel": mujoco.mjtSensor.mjSENS_FRAMELINVEL,
    }
    for sensor_name, sensor_type in expected_sensors.items():
        sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
        assert sensor_id >= 0, f"missing sensor {sensor_name}"
        assert int(model.sensor_type[sensor_id]) == int(sensor_type)

    # The home keyframe must place the pelvis at the contract standing height.
    data = mujoco.MjData(model)
    assert model.nkey == 1
    assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, 0) == "home"
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    assert data.qpos[2] == pytest.approx(0.78)
    assert data.qpos[3:7] == pytest.approx([1.0, 0.0, 0.0, 0.0])

    assert model.opt.timestep == pytest.approx(contract.physics_dt)


# ---------------------------------------------------------------------------
# Test 3
# ---------------------------------------------------------------------------
def test_quaternion_projected_gravity_conventions() -> None:
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        quat_rotate_inverse_wxyz(identity, [0.0, 0.0, -1.0]),
        [0.0, 0.0, -1.0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        compute_projected_gravity(identity),
        [0.0, 0.0, -1.0],
        atol=1e-12,
    )

    # +90 deg nose-up pitch. In the x-forward, y-left, z-up frame this is a
    # right-handed rotation about -Y: q = [cos(45), 0, -sin(45), 0].
    # Gravity is therefore projected onto the body -X axis.
    pitch_90 = np.array([math.cos(math.pi / 4.0), 0.0, -math.sin(math.pi / 4.0), 0.0])
    np.testing.assert_allclose(
        quat_rotate_inverse_wxyz(pitch_90, [0.0, 0.0, -1.0]),
        [-1.0, 0.0, 0.0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        compute_projected_gravity(pitch_90),
        [-1.0, 0.0, 0.0],
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# Test 4
# ---------------------------------------------------------------------------
def test_assemble_observation_is_deterministic_float32_78d() -> None:
    contract = load_contract(CONTRACT_PATH)
    n = contract.num_joints

    base_ang_vel = np.array([0.10, -0.20, 0.30])
    projected_gravity = np.array([0.0, 0.0, -1.0])
    cmd_vel = np.array([1.5, -0.5, 0.25])
    dof_pos = np.linspace(-0.4, 0.4, n)
    dof_vel = np.linspace(-1.0, 1.0, n)
    prev_action = np.linspace(-2.0, 2.0, n)

    observation = assemble_observation(
        base_ang_vel,
        projected_gravity,
        cmd_vel,
        dof_pos,
        dof_vel,
        prev_action,
        contract=contract,
    )

    assert observation.shape == (78,)
    assert observation.dtype == np.float32

    layout = contract.observation
    expected = np.concatenate(
        [
            base_ang_vel * layout.base_ang_vel_scale,
            projected_gravity * layout.projected_gravity_scale,
            cmd_vel * np.asarray(layout.cmd_vel_scale),
            (dof_pos - contract.q_default) * layout.dof_pos_scale,
            dof_vel * layout.dof_vel_scale,
            prev_action * layout.prev_action_scale,
        ]
    ).astype(np.float32)
    np.testing.assert_allclose(observation, expected, rtol=0.0, atol=1e-6)

    # Verify each term against explicit manual slice offsets.
    slices = contract.observation_slices
    np.testing.assert_allclose(
        observation[slices["base_ang_vel"]],
        base_ang_vel * 0.25,
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        observation[slices["projected_gravity"]],
        projected_gravity,
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        observation[slices["cmd_vel"]],
        cmd_vel * np.array([2.0, 2.0, 0.25]),
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        observation[slices["dof_pos"]],
        dof_pos - contract.q_default,
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        observation[slices["dof_vel"]],
        dof_vel * 0.05,
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        observation[slices["prev_action"]],
        prev_action,
        rtol=0.0,
        atol=1e-6,
    )

    repeated = assemble_observation(
        base_ang_vel,
        projected_gravity,
        cmd_vel,
        dof_pos,
        dof_vel,
        prev_action,
        contract=contract,
    )
    np.testing.assert_array_equal(observation, repeated)


# ---------------------------------------------------------------------------
# Test 5
# ---------------------------------------------------------------------------
def test_policy_metadata_sidecar_roundtrip_and_contract_validation() -> None:
    contract = load_contract(CONTRACT_PATH)
    sidecar = PolicyMetadataSidecar.from_contract(
        contract,
        policy_name="g1_23dof_unit_test",
        source="unit-test",
        notes="contract validation fixture",
    )

    payload = sidecar.to_json(indent=2)
    decoded = json.loads(payload)
    assert decoded["obs_dim"] == 78
    assert len(decoded["joint_names"]) == 23
    assert decoded["joint_names"] == list(contract.joint_names)

    restored = PolicyMetadataSidecar.from_json(payload)
    assert restored == sidecar
    assert restored.validate_against(contract) is restored

    wrong_order = sidecar.model_copy(
        update={"joint_names": tuple(reversed(sidecar.joint_names))}
    )
    with pytest.raises(ValueError, match="joint order"):
        wrong_order.validate_against(contract)

    wrong_obs_dim = sidecar.model_copy(update={"obs_dim": 77})
    with pytest.raises(ValueError, match="obs_dim"):
        wrong_obs_dim.validate_against(contract)

    wrong_action_scale = sidecar.model_copy(update={"action_scale": 0.5})
    with pytest.raises(ValueError, match="action_scale"):
        wrong_action_scale.validate_against(contract)


# ---------------------------------------------------------------------------
# Test 6
# ---------------------------------------------------------------------------
def test_pd_target_torque_is_clamped_within_limits() -> None:
    contract = load_contract(CONTRACT_PATH)
    n = contract.num_joints
    q_default = contract.q_default
    limits = np.asarray(
        [joint.tau_limit for joint in contract.joints], dtype=np.float64
    )
    kp = np.asarray([joint.kp for joint in contract.joints], dtype=np.float64)
    kd = np.asarray([joint.kd for joint in contract.joints], dtype=np.float64)

    zero_action = np.zeros(n)
    at_default = compute_pd_target_torque(
        q_default, np.zeros(n), zero_action, contract=contract
    )
    assert at_default.shape == (n,)
    assert at_default.dtype == np.float32
    np.testing.assert_allclose(at_default, 0.0, atol=1e-7)

    # Push the raw target far beyond the torque envelope in both directions.
    high_action = np.full(n, 1000.0)
    tau_high = compute_pd_target_torque(
        q_default - 1.0, np.zeros(n), high_action, contract=contract
    )
    low_action = np.full(n, -1000.0)
    tau_low = compute_pd_target_torque(
        q_default + 1.0, np.zeros(n), low_action, contract=contract
    )

    assert np.all(tau_high <= limits)
    assert np.all(tau_low >= -limits)
    np.testing.assert_allclose(tau_high, limits, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(tau_low, -limits, rtol=0.0, atol=1e-5)

    # Verify the unclipped PD law in the linear region.
    q = q_default + 0.01
    dq = np.full(n, 0.1)
    action = np.full(n, 0.2)
    expected = kp * (q_default + contract.action_scale * action - q) - kd * dq
    expected = np.clip(expected, -limits, limits).astype(np.float32)
    np.testing.assert_allclose(
        compute_pd_target_torque(q, dq, action, contract=contract),
        expected,
        rtol=0.0,
        atol=1e-6,
    )
