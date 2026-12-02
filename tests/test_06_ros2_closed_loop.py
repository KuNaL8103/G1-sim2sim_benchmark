"""Closed-loop ROS 2 tests for the ONNX policy graph."""

from __future__ import annotations

import importlib.util
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts" / "policies"

try:
    from g1_sim2sim.ros_nodes.mujoco_sim_node import MujocoSimNode
    from g1_sim2sim.ros_nodes.onnx_policy_node import OnnxPolicyNode
    from g1_sim2sim.train import DEFAULT_VARIANT_NAMES
except ModuleNotFoundError:  # Allow running in-place before the first build.
    sys.path.insert(0, str(REPO_ROOT / "src" / "g1_sim2sim"))
    from g1_sim2sim.ros_nodes.mujoco_sim_node import MujocoSimNode
    from g1_sim2sim.ros_nodes.onnx_policy_node import OnnxPolicyNode
    from g1_sim2sim.train import DEFAULT_VARIANT_NAMES


@pytest.fixture(scope="module", autouse=True)
def ros_context():
    import rclpy

    if not rclpy.ok():
        rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


class _RosHarness:
    def __init__(
        self,
        *,
        with_sim: bool = False,
        policy_kwargs: dict | None = None,
    ) -> None:
        import rclpy
        from geometry_msgs.msg import Twist, TwistStamped
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from sensor_msgs.msg import Imu, JointState
        from std_msgs.msg import Bool, Float64MultiArray

        assert rclpy.ok()
        self.received: dict[str, object] = {}
        self.executor = SingleThreadedExecutor()
        self.probe = Node(f"g1_closed_loop_probe_{uuid.uuid4().hex[:8]}")
        self.sim = MujocoSimNode(enable_timer=False) if with_sim else None
        self.policy = OnnxPolicyNode(
            onnx_path=ARTIFACTS / "full_dr_seed101.onnx",
            enable_timer=False,
            **(policy_kwargs or {}),
        )

        self.executor.add_node(self.probe)
        if self.sim is not None:
            self.executor.add_node(self.sim)
        self.executor.add_node(self.policy)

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
        self.probe.create_subscription(
            TwistStamped,
            "/g1/pelvis_twist",
            lambda msg: self.received.__setitem__("pelvis_twist", msg),
            10,
        )
        self.probe.create_subscription(
            Bool,
            "/g1/is_fallen",
            lambda msg: self.received.__setitem__("is_fallen", msg),
            10,
        )
        self.cmd_pub = self.probe.create_publisher(Twist, "/cmd_vel", 10)
        self.joint_pub = self.probe.create_publisher(JointState, "/g1/joint_states", 10)
        self.imu_pub = self.probe.create_publisher(Imu, "/g1/imu", 10)
        self.spin_for(0.25)

    def spin_for(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.01)

    def publish_cmd(
        self, vx: float, vy: float, wz: float, *, settle: float = 0.1
    ) -> None:
        from geometry_msgs.msg import Twist

        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        self.cmd_pub.publish(msg)
        self.spin_for(settle)

    def publish_policy_inputs(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        *,
        quat_wxyz: np.ndarray | None = None,
        ang_vel: np.ndarray | None = None,
        reverse_names: bool = False,
    ) -> None:
        from sensor_msgs.msg import Imu, JointState

        names = list(self.policy.contract.joint_names)
        positions = np.asarray(q, dtype=np.float64).copy()
        velocities = np.asarray(dq, dtype=np.float64).copy()
        if reverse_names:
            names = list(reversed(names))
            positions = positions[::-1]
            velocities = velocities[::-1]

        joint_state = JointState()
        joint_state.name = names
        joint_state.position = [float(value) for value in positions]
        joint_state.velocity = [float(value) for value in velocities]
        self.joint_pub.publish(joint_state)

        quat = (
            np.array([1.0, 0.0, 0.0, 0.0])
            if quat_wxyz is None
            else np.asarray(quat_wxyz, dtype=np.float64)
        )
        omega = (
            np.zeros(3) if ang_vel is None else np.asarray(ang_vel, dtype=np.float64)
        )
        imu = Imu()
        imu.orientation.w = float(quat[0])
        imu.orientation.x = float(quat[1])
        imu.orientation.y = float(quat[2])
        imu.orientation.z = float(quat[3])
        imu.angular_velocity.x = float(omega[0])
        imu.angular_velocity.y = float(omega[1])
        imu.angular_velocity.z = float(omega[2])
        self.imu_pub.publish(imu)
        self.spin_for(0.15)

    def policy_obs(self) -> np.ndarray:
        message = self.received["policy_obs"]
        return np.asarray(message.data, dtype=np.float32)

    def policy_action(self) -> np.ndarray:
        message = self.received["joint_cmd"]
        return np.asarray(message.data, dtype=np.float32)

    def close(self) -> None:
        if self.sim is not None:
            self.executor.remove_node(self.sim)
        self.executor.remove_node(self.policy)
        self.executor.remove_node(self.probe)
        self.executor.shutdown()
        if self.sim is not None:
            self.sim.destroy_node()
        self.policy.destroy_node()
        self.probe.destroy_node()


def _closed_loop(
    vx: float, vy: float, wz: float
) -> tuple[_RosHarness, float, float, float, bool, float]:
    harness = _RosHarness(with_sim=True)
    try:
        harness.publish_cmd(vx, vy, wz)
        harness.sim.publish_state()
        harness.spin_for(0.2)

        for _ in range(100):
            action = None
            for _ in range(10):
                action = harness.policy.step_once()
                if action is not None:
                    break
                harness.spin_for(0.01)
            assert action is not None

            for _ in range(10):
                harness.spin_for(0.01)
                if np.array_equal(harness.sim.commanded_action, action):
                    break
            else:
                pytest.fail("simulator did not receive /g1/joint_cmd")

            harness.sim.step_once()
            harness.spin_for(0.02)

        state = harness.sim.sim.get_raw_state()
        twist = harness.received.get("pelvis_twist")
        fallen_msg = harness.received.get("is_fallen")
        assert twist is not None
        assert fallen_msg is not None
        return (
            harness,
            float(state.pelvis_pos[0]),
            float(twist.twist.linear.x),
            float(twist.twist.linear.y),
            bool(fallen_msg.data),
            float(twist.twist.angular.z),
        )
    except Exception:
        harness.close()
        raise


# ---------------------------------------------------------------------------
# Test 1
# ---------------------------------------------------------------------------
def test_policy_node_waits_for_joint_state_and_imu() -> None:
    harness = _RosHarness()
    try:
        assert harness.policy.step_once() is None
        harness.spin_for(0.1)
        assert "joint_cmd" not in harness.received
        assert "policy_obs" not in harness.received
    finally:
        harness.close()


# ---------------------------------------------------------------------------
# Test 2
# ---------------------------------------------------------------------------
def test_joint_state_order_is_remapped_to_canonical() -> None:
    harness = _RosHarness()
    try:
        q = np.linspace(-0.2, 0.25, 23)
        dq = np.linspace(-1.0, 1.0, 23)

        harness.publish_policy_inputs(q, dq)
        assert harness.policy.step_once() is not None
        harness.spin_for(0.05)
        canonical_obs = harness.policy_obs().copy()
        canonical_action = harness.policy_action().copy()

        harness.policy.prev_action = np.zeros(23, dtype=np.float32)
        harness.publish_policy_inputs(q, dq, reverse_names=True)
        assert harness.policy.step_once() is not None
        harness.spin_for(0.05)
        reversed_obs = harness.policy_obs().copy()
        reversed_action = harness.policy_action().copy()

        np.testing.assert_array_equal(canonical_obs, reversed_obs)
        np.testing.assert_array_equal(canonical_action, reversed_action)
    finally:
        harness.close()


# ---------------------------------------------------------------------------
# Test 3
# ---------------------------------------------------------------------------
def test_cmd_vel_is_clamped_and_scaled_in_observation() -> None:
    harness = _RosHarness()
    try:
        q = np.zeros(23)
        dq = np.zeros(23)
        harness.publish_policy_inputs(q, dq)
        harness.publish_cmd(5.0, -3.0, 9.0)
        assert harness.policy.step_once() is not None
        harness.spin_for(0.05)

        observation = harness.policy_obs()
        np.testing.assert_allclose(
            observation[6:9],
            np.array([1.5 * 2.0, -0.6 * 2.0, 1.5 * 0.25], dtype=np.float32),
            rtol=0.0,
            atol=1e-6,
        )
    finally:
        harness.close()


# ---------------------------------------------------------------------------
# Test 4
# ---------------------------------------------------------------------------
def test_closed_loop_forward_walking() -> None:
    harness, pelvis_x, twist_x, _, fallen, _ = _closed_loop(0.4, 0.0, 0.0)
    try:
        assert fallen is False
        assert pelvis_x > 0.03
        assert twist_x > 0.0
        assert harness.sim.sim.get_raw_state().sim_time == pytest.approx(2.0, abs=1e-6)
    finally:
        harness.close()


# ---------------------------------------------------------------------------
# Test 5
# ---------------------------------------------------------------------------
def test_closed_loop_lateral_strafing() -> None:
    harness, _, _, twist_y, fallen, _ = _closed_loop(0.0, 0.25, 0.0)
    try:
        assert fallen is False
        assert twist_y > 0.0
    finally:
        harness.close()


# ---------------------------------------------------------------------------
# Test 6
# ---------------------------------------------------------------------------
def test_closed_loop_yaw_tracking() -> None:
    harness, _, _, _, fallen, twist_wz = _closed_loop(0.0, 0.0, 0.5)
    try:
        assert fallen is False
        assert twist_wz > 0.2
    finally:
        harness.close()


# ---------------------------------------------------------------------------
# Test 7
# ---------------------------------------------------------------------------
def test_cmd_vel_timeout_decays_to_zero() -> None:
    harness = _RosHarness(
        policy_kwargs={
            "use_cmd_vel_timeout": True,
            "cmd_vel_timeout_sec": 0.1,
        }
    )
    try:
        harness.publish_policy_inputs(np.zeros(23), np.zeros(23))
        harness.publish_cmd(0.4, 0.0, 0.0, settle=0.02)
        assert harness.policy.step_once() is not None
        harness.spin_for(0.05)
        fresh_observation = harness.policy_obs()
        assert fresh_observation[6] > 0.0

        time.sleep(0.15)
        assert harness.policy.step_once() is not None
        harness.spin_for(0.05)
        stale_observation = harness.policy_obs()
        np.testing.assert_allclose(stale_observation[6:9], 0.0, atol=1e-7)
    finally:
        harness.close()


# ---------------------------------------------------------------------------
# Test 8
# ---------------------------------------------------------------------------
def test_sim2sim_launch_loads_and_resolves_all_variants() -> None:
    launch_path = REPO_ROOT / "src" / "g1_sim2sim" / "launch" / "sim2sim_g1.launch.py"
    assert launch_path.is_file()
    spec = importlib.util.spec_from_file_location("sim2sim_g1_launch", launch_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    description = module.generate_launch_description()
    assert description is not None

    for variant in DEFAULT_VARIANT_NAMES:
        resolved = module.resolve_onnx_path(variant, "101")
        path = Path(resolved)
        assert path.is_file()
        assert path.name == f"{variant}_seed101.onnx"
