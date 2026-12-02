"""ROS 2 Jazzy node for the headless CPU MuJoCo G1 simulation."""

from __future__ import annotations

from typing import Any

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, Float64MultiArray
from std_srvs.srv import Trigger

from ..sim import G1MujocoSim, G1SimState


def _stamp_from_seconds(seconds: float) -> TimeMsg:
    nanoseconds = int(round(float(seconds) * 1_000_000_000))
    return TimeMsg(
        sec=nanoseconds // 1_000_000_000,
        nanosec=nanoseconds % 1_000_000_000,
    )


class MujocoSimNode(Node):
    """Owns one :class:`G1MujocoSim` and exposes it over the ROS graph."""

    def __init__(
        self,
        *,
        enable_timer: bool | None = None,
        control_rate_hz: float | None = None,
        **kwargs: Any,
    ) -> None:
        overrides = list(kwargs.pop("parameter_overrides", []) or [])
        if enable_timer is not None:
            overrides = [
                parameter for parameter in overrides if parameter.name != "enable_timer"
            ]
            overrides.append(Parameter("enable_timer", value=bool(enable_timer)))
        if control_rate_hz is not None:
            overrides = [
                parameter
                for parameter in overrides
                if parameter.name != "control_rate_hz"
            ]
            overrides.append(Parameter("control_rate_hz", value=float(control_rate_hz)))
        if overrides:
            kwargs["parameter_overrides"] = overrides

        super().__init__("mujoco_sim_node", **kwargs)

        self.declare_parameter("control_rate_hz", 50.0)
        self.declare_parameter("enable_timer", True)

        control_rate_hz = float(self.get_parameter("control_rate_hz").value)
        if not np.isfinite(control_rate_hz) or control_rate_hz <= 0.0:
            raise ValueError("control_rate_hz must be finite and positive")
        self.control_rate_hz = control_rate_hz
        self.enable_timer = bool(self.get_parameter("enable_timer").value)

        self.sim = G1MujocoSim()
        self._command = np.zeros(self.sim.contract.num_joints, dtype=np.float32)

        self._joint_state_pub = self.create_publisher(
            JointState, "/g1/joint_states", 10
        )
        self._imu_pub = self.create_publisher(Imu, "/g1/imu", 10)
        self._is_fallen_pub = self.create_publisher(Bool, "/g1/is_fallen", 10)
        self._pelvis_twist_pub = self.create_publisher(
            TwistStamped, "/g1/pelvis_twist", 10
        )
        self.create_subscription(
            Float64MultiArray,
            "/g1/joint_cmd",
            self._on_joint_cmd,
            10,
        )
        self.create_service(Trigger, "/g1/reset_sim", self._on_reset_sim)

        self._timer = None
        if self.enable_timer:
            self._timer = self.create_timer(1.0 / self.control_rate_hz, self._on_timer)

        self.get_logger().info(
            "mujoco_sim_node ready: "
            f"control_rate_hz={self.control_rate_hz:.1f}, "
            f"enable_timer={self.enable_timer}"
        )

    @property
    def commanded_action(self) -> np.ndarray:
        """Return a copy of the latest raw 23-D command."""
        return self._command.copy()

    def _on_timer(self) -> None:
        try:
            self.step_once()
        except Exception as exc:  # keep the graph alive; surface the failure
            self.get_logger().error(f"simulation step failed: {exc}")

    def step_once(self) -> G1SimState:
        """Advance one 50 Hz control interval and publish the new state."""
        state = self.sim.step(self._command)
        self.publish_state(state)
        return state

    def publish_state(self, state: G1SimState | None = None) -> None:
        """Publish joint state, IMU, and fall status for one snapshot."""
        if state is None:
            state = self.sim.get_raw_state()

        stamp = _stamp_from_seconds(state.sim_time)

        joint_state = JointState()
        joint_state.header.stamp = stamp
        joint_state.header.frame_id = "pelvis"
        joint_state.name = list(self.sim.contract.joint_names)
        joint_state.position = [float(value) for value in state.joint_pos]
        joint_state.velocity = [float(value) for value in state.joint_vel]
        joint_state.effort = [float(value) for value in state.applied_torque]
        self._joint_state_pub.publish(joint_state)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "pelvis"
        imu.orientation.w = float(state.pelvis_quat_wxyz[0])
        imu.orientation.x = float(state.pelvis_quat_wxyz[1])
        imu.orientation.y = float(state.pelvis_quat_wxyz[2])
        imu.orientation.z = float(state.pelvis_quat_wxyz[3])
        imu.angular_velocity.x = float(state.base_ang_vel_body[0])
        imu.angular_velocity.y = float(state.base_ang_vel_body[1])
        imu.angular_velocity.z = float(state.base_ang_vel_body[2])
        imu.linear_acceleration.x = float(state.base_lin_acc_body[0])
        imu.linear_acceleration.y = float(state.base_lin_acc_body[1])
        imu.linear_acceleration.z = float(state.base_lin_acc_body[2])
        self._imu_pub.publish(imu)

        self._is_fallen_pub.publish(Bool(data=bool(state.is_fallen)))

        pelvis_twist = TwistStamped()
        pelvis_twist.header.stamp = stamp
        pelvis_twist.header.frame_id = "pelvis"
        pelvis_twist.twist.linear.x = float(state.base_lin_vel_body[0])
        pelvis_twist.twist.linear.y = float(state.base_lin_vel_body[1])
        pelvis_twist.twist.linear.z = float(state.base_lin_vel_body[2])
        pelvis_twist.twist.angular.x = float(state.base_ang_vel_body[0])
        pelvis_twist.twist.angular.y = float(state.base_ang_vel_body[1])
        pelvis_twist.twist.angular.z = float(state.base_ang_vel_body[2])
        self._pelvis_twist_pub.publish(pelvis_twist)

    def _on_joint_cmd(self, msg: Float64MultiArray) -> None:
        values = np.asarray(msg.data, dtype=np.float32).reshape(-1)
        expected = self.sim.contract.num_joints
        if values.size != expected:
            self.get_logger().warning(
                "ignoring /g1/joint_cmd with "
                f"{values.size} values; expected {expected}"
            )
            return
        if not np.all(np.isfinite(values)):
            self.get_logger().warning(
                "ignoring /g1/joint_cmd containing non-finite values"
            )
            return
        self._command = values.copy()

    def _on_reset_sim(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        del request  # unused, but required by the service signature
        state = self.sim.reset()
        self._command = np.zeros(self.sim.contract.num_joints, dtype=np.float32)
        self.publish_state(state)
        response.success = True
        response.message = "simulation reset to the home keyframe"
        self.get_logger().info("simulation reset via /g1/reset_sim")
        return response

    def destroy_node(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node: MujocoSimNode | None = None
    try:
        node = MujocoSimNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            try:
                node.destroy_node()
            except KeyboardInterrupt:
                pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
