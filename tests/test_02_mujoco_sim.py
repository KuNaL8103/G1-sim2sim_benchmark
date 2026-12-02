"""Tests for the headless MuJoCo wrapper and ROS 2 simulation node."""

from __future__ import annotations

import math
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    from g1_sim2sim.contract import load_contract
    from g1_sim2sim.sim import G1MujocoSim, G1SimState
except ModuleNotFoundError:  # Allow running in-place before the first build.
    sys.path.insert(0, str(REPO_ROOT / "src" / "g1_sim2sim"))
    from g1_sim2sim.contract import load_contract
    from g1_sim2sim.sim import G1MujocoSim, G1SimState


def _standing_sim() -> G1MujocoSim:
    sim = G1MujocoSim()
    sim.reset(seed=0)
    return sim


# ---------------------------------------------------------------------------
# Test 1
# ---------------------------------------------------------------------------
def test_reset_places_robot_in_nominal_standing_pose() -> None:
    sim = G1MujocoSim()
    state = sim.reset(seed=7)

    assert isinstance(state, G1SimState)
    assert state.sim_time == pytest.approx(0.0)
    assert state.pelvis_pos[2] == pytest.approx(0.78, abs=0.02)
    assert state.is_fallen is False
    np.testing.assert_allclose(state.projected_gravity, [0.0, 0.0, -1.0], atol=1e-7)
    assert np.linalg.norm(state.pelvis_quat_wxyz) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(state.base_lin_vel_body, 0.0, atol=1e-12)
    np.testing.assert_allclose(state.base_ang_vel_body, 0.0, atol=1e-12)
    np.testing.assert_allclose(state.joint_vel, 0.0, atol=1e-12)
    np.testing.assert_allclose(state.applied_torque, 0.0, atol=1e-12)
    np.testing.assert_array_equal(state.prev_action, np.zeros(23))


# ---------------------------------------------------------------------------
# Test 2
# ---------------------------------------------------------------------------
def test_zero_action_pd_hold_remains_upright_for_two_seconds() -> None:
    sim = _standing_sim()
    state = sim.get_raw_state()

    for _ in range(100):
        state = sim.step(np.zeros(23, dtype=np.float32))

    assert state.sim_time == pytest.approx(2.0, abs=1e-6)
    assert state.is_fallen is False
    assert state.pelvis_pos[2] > 0.68
    assert state.projected_gravity[2] < -0.95
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -state.projected_gravity[2]))))
    assert tilt_deg < 10.0


# ---------------------------------------------------------------------------
# Test 3
# ---------------------------------------------------------------------------
def test_step_decimation_timing_and_observation_contract() -> None:
    sim = _standing_sim()
    initial = sim.get_raw_state()

    action = np.linspace(-0.2, 0.2, 23).astype(np.float32)
    state = sim.step(action)

    assert state.sim_time - initial.sim_time == pytest.approx(0.020, abs=1e-6)
    assert state.prev_action.dtype == np.float32
    np.testing.assert_array_equal(state.prev_action, action)
    np.testing.assert_array_equal(sim.prev_action, action)

    cmd_vel = np.array([1.0, -0.25, 0.5])
    observation = sim.get_observation(cmd_vel)
    assert observation.shape == (78,)
    assert observation.dtype == np.float32
    np.testing.assert_array_equal(observation[55:78], action)

    again = sim.get_observation(cmd_vel)
    np.testing.assert_array_equal(observation, again)

    alias_sim = _standing_sim()
    alias_state = alias_sim.step_control_decimated(np.zeros(23, dtype=np.float32))
    assert alias_state.sim_time == pytest.approx(0.020, abs=1e-6)


# ---------------------------------------------------------------------------
# Test 4
# ---------------------------------------------------------------------------
def test_two_simulators_are_bitwise_deterministic() -> None:
    sim_a = G1MujocoSim()
    sim_b = G1MujocoSim()
    sim_a.reset(seed=1234)
    sim_b.reset(seed=1234)

    rng = np.random.default_rng(7)
    cmd_vel = np.array([0.5, -0.25, 0.1])

    for _ in range(50):
        action = rng.uniform(-0.75, 0.75, 23).astype(np.float32)
        state_a = sim_a.step(action)
        state_b = sim_b.step(action)

        np.testing.assert_array_equal(sim_a.data.qpos, sim_b.data.qpos)
        np.testing.assert_array_equal(sim_a.data.qvel, sim_b.data.qvel)
        np.testing.assert_array_equal(
            sim_a.get_observation(cmd_vel), sim_b.get_observation(cmd_vel)
        )
        np.testing.assert_array_equal(state_a.prev_action, state_b.prev_action)


# ---------------------------------------------------------------------------
# Test 5
# ---------------------------------------------------------------------------
def test_fall_detection_from_height_and_pitch_override() -> None:
    sim = G1MujocoSim()
    home = sim.home_qpos

    low = home.copy()
    low[2] = 0.25
    state_low = sim.reset(qpos_override=low)
    assert state_low.is_fallen is True

    pitched = home.copy()
    half_angle = math.radians(75.0) / 2.0
    pitched[3:7] = [
        math.cos(half_angle),
        0.0,
        math.sin(half_angle),
        0.0,
    ]
    state_pitched = sim.reset(qpos_override=pitched)
    assert state_pitched.is_fallen is True
    assert state_pitched.projected_gravity[2] > -0.5

    state_upright = sim.reset()
    assert state_upright.is_fallen is False


# ---------------------------------------------------------------------------
# Test 6
# ---------------------------------------------------------------------------
def test_extreme_action_torque_is_saturated_per_joint() -> None:
    sim = _standing_sim()
    contract = load_contract()
    limits = np.asarray(
        [joint.tau_limit for joint in contract.joints], dtype=np.float64
    )

    state = sim.step(np.full(23, 100.0, dtype=np.float32))

    assert np.all(np.abs(state.applied_torque) <= limits + 1e-6)
    assert np.all(sim.last_step_peak_torque <= limits + 1e-6)
    np.testing.assert_allclose(
        np.abs(state.applied_torque), limits, rtol=0.0, atol=1e-3
    )


# ---------------------------------------------------------------------------
# ROS 2 helpers
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ros_context():
    import rclpy

    if not rclpy.ok():
        rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


class _RosHarness:
    def __init__(self, *, enable_timer: bool = False) -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from sensor_msgs.msg import Imu, JointState
        from std_msgs.msg import Bool

        from g1_sim2sim.ros_nodes.mujoco_sim_node import MujocoSimNode

        assert rclpy.ok()
        self.received: dict[str, object] = {}
        self.executor = SingleThreadedExecutor()
        self.node = MujocoSimNode(
            parameter_overrides=[Parameter("enable_timer", value=enable_timer)]
        )
        self.probe = Node(f"g1_sim_test_probe_{uuid.uuid4().hex[:8]}")
        self.executor.add_node(self.node)
        self.executor.add_node(self.probe)

        self.probe.create_subscription(
            JointState,
            "/g1/joint_states",
            lambda msg: self.received.__setitem__("joint_states", msg),
            10,
        )
        self.probe.create_subscription(
            Imu,
            "/g1/imu",
            lambda msg: self.received.__setitem__("imu", msg),
            10,
        )
        self.probe.create_subscription(
            Bool,
            "/g1/is_fallen",
            lambda msg: self.received.__setitem__("is_fallen", msg),
            10,
        )

    def spin_for(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.01)

    def close(self) -> None:
        self.executor.remove_node(self.node)
        self.executor.remove_node(self.probe)
        self.executor.shutdown()
        self.node.destroy_node()
        self.probe.destroy_node()


# ---------------------------------------------------------------------------
# Test 7
# ---------------------------------------------------------------------------
@pytest.mark.usefixtures("ros_context")
def test_timer_ignores_invalid_rclpy_context(monkeypatch) -> None:
    harness = _RosHarness(enable_timer=False)
    calls: list[int] = []
    try:
        monkeypatch.setattr(
            harness.node, "step_once", lambda: calls.append(1)
        )
        import rclpy

        with monkeypatch.context() as context_patch:
            context_patch.setattr(rclpy, "ok", lambda: False)
            harness.node._on_timer()
        assert calls == []
    finally:
        harness.close()


@pytest.mark.usefixtures("ros_context")
def test_mujoco_sim_node_publishes_state_topics() -> None:
    harness = _RosHarness(enable_timer=False)
    try:
        harness.spin_for(0.4)
        expected = {"joint_states", "imu", "is_fallen"}
        for _ in range(30):
            harness.node.step_once()
            harness.spin_for(0.05)
            if expected.issubset(harness.received):
                break

        assert expected.issubset(harness.received)

        joint_state = harness.received["joint_states"]
        assert list(joint_state.name) == list(harness.node.sim.contract.joint_names)
        assert len(joint_state.position) == 23
        assert len(joint_state.velocity) == 23
        assert len(joint_state.effort) == 23
        assert joint_state.header.stamp.sec >= 0

        imu = harness.received["imu"]
        norm = math.sqrt(
            imu.orientation.w**2
            + imu.orientation.x**2
            + imu.orientation.y**2
            + imu.orientation.z**2
        )
        assert norm == pytest.approx(1.0, abs=1e-5)
        assert imu.header.frame_id == "pelvis"

        fallen_msg = harness.received["is_fallen"]
        assert fallen_msg.data is False
    finally:
        harness.close()


# ---------------------------------------------------------------------------
# Test 8
# ---------------------------------------------------------------------------
@pytest.mark.usefixtures("ros_context")
def test_mujoco_sim_node_command_and_reset_service() -> None:
    from std_msgs.msg import Float64MultiArray
    from std_srvs.srv import Trigger

    harness = _RosHarness(enable_timer=False)
    try:
        harness.spin_for(0.4)
        command_pub = harness.probe.create_publisher(
            Float64MultiArray, "/g1/joint_cmd", 10
        )
        action = np.linspace(0.4, 1.2, 23).astype(np.float32)
        command = Float64MultiArray()
        command.data = [float(value) for value in action]

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            command_pub.publish(command)
            harness.spin_for(0.05)
            if np.array_equal(harness.node.commanded_action, action):
                break
        np.testing.assert_array_equal(harness.node.commanded_action, action)

        before = harness.node.sim.get_raw_state()
        state = before
        for _ in range(5):
            state = harness.node.step_once()
            harness.spin_for(0.01)
        assert np.linalg.norm(state.joint_pos - before.joint_pos) > 1e-3
        np.testing.assert_array_equal(harness.node.sim.prev_action, action)

        client = harness.probe.create_client(Trigger, "/g1/reset_sim")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not client.service_is_ready():
            harness.spin_for(0.05)
        assert client.service_is_ready()

        future = client.call_async(Trigger.Request())
        harness.executor.spin_until_future_complete(future, timeout_sec=5.0)
        assert future.done()
        response = future.result()
        assert response is not None
        assert response.success is True

        reset_state = harness.node.sim.get_raw_state()
        assert reset_state.sim_time == pytest.approx(0.0, abs=1e-12)
        assert reset_state.pelvis_pos[2] == pytest.approx(0.78, abs=1e-9)
        np.testing.assert_array_equal(
            harness.node.commanded_action, np.zeros(23, dtype=np.float32)
        )
        np.testing.assert_array_equal(
            harness.node.sim.prev_action, np.zeros(23, dtype=np.float32)
        )
    finally:
        harness.close()
