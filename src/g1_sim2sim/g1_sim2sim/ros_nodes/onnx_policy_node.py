"""ROS 2 ONNX policy inference node for the G1 closed-loop Sim2Sim graph."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

from ..contract import (
    G1Contract,
    assemble_observation,
    compute_projected_gravity,
    load_contract,
)
from ..disturbances import (
    ObservationNoiseModel,
    load_disturbance_config,
    parse_disturbance_command,
)
from ..inference import OnnxPolicyRunner

CMD_VEL_LOWER = np.array([-1.0, -0.6, -1.5], dtype=np.float64)
CMD_VEL_UPPER = np.array([1.5, 0.6, 1.5], dtype=np.float64)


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


def default_onnx_path() -> str:
    """Return the resolved default full_dr seed-101 ONNX policy path."""
    return str((_artifacts_dir() / "full_dr_seed101.onnx").resolve())


class OnnxPolicyNode(Node):
    """Assembles the contract observation from ROS messages and runs ONNX."""

    def __init__(
        self,
        *,
        onnx_path: str | Path | None = None,
        control_rate_hz: float | None = None,
        enable_timer: bool | None = None,
        use_cmd_vel_timeout: bool | None = None,
        cmd_vel_timeout_sec: float | None = None,
        enable_disturbances: bool | None = None,
        disturbance_config_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        overrides = list(kwargs.pop("parameter_overrides", []) or [])

        def add_override(name: str, value: Any) -> None:
            nonlocal overrides
            if value is None:
                return
            overrides = [parameter for parameter in overrides if parameter.name != name]
            overrides.append(Parameter(name, value=value))

        add_override(
            "onnx_path",
            None if onnx_path is None else str(Path(onnx_path).expanduser()),
        )
        add_override(
            "control_rate_hz",
            None if control_rate_hz is None else float(control_rate_hz),
        )
        add_override(
            "enable_timer",
            None if enable_timer is None else bool(enable_timer),
        )
        add_override(
            "use_cmd_vel_timeout",
            None if use_cmd_vel_timeout is None else bool(use_cmd_vel_timeout),
        )
        add_override(
            "cmd_vel_timeout_sec",
            None if cmd_vel_timeout_sec is None else float(cmd_vel_timeout_sec),
        )
        add_override(
            "enable_disturbances",
            None if enable_disturbances is None else bool(enable_disturbances),
        )
        add_override(
            "disturbance_config_path",
            None if disturbance_config_path is None else str(disturbance_config_path),
        )
        if overrides:
            kwargs["parameter_overrides"] = overrides

        super().__init__("onnx_policy_node", **kwargs)

        self.declare_parameter("onnx_path", default_onnx_path())
        self.declare_parameter("control_rate_hz", 50.0)
        self.declare_parameter("enable_timer", True)
        self.declare_parameter("use_cmd_vel_timeout", False)
        self.declare_parameter("cmd_vel_timeout_sec", 0.5)
        self.declare_parameter("enable_disturbances", False)
        self.declare_parameter("disturbance_config_path", "")

        self.onnx_path = Path(str(self.get_parameter("onnx_path").value)).expanduser()
        control_rate_hz = float(self.get_parameter("control_rate_hz").value)
        if not np.isfinite(control_rate_hz) or control_rate_hz <= 0.0:
            raise ValueError("control_rate_hz must be finite and positive")
        self.control_rate_hz = control_rate_hz
        self.enable_timer = bool(self.get_parameter("enable_timer").value)
        self.use_cmd_vel_timeout = bool(self.get_parameter("use_cmd_vel_timeout").value)
        self.cmd_vel_timeout_sec = float(
            self.get_parameter("cmd_vel_timeout_sec").value
        )
        if self.cmd_vel_timeout_sec <= 0.0:
            raise ValueError("cmd_vel_timeout_sec must be positive")
        self.enable_disturbances = bool(
            self.get_parameter("enable_disturbances").value
        )
        self.disturbance_config_path = str(
            self.get_parameter("disturbance_config_path").value
        )

        self.contract: G1Contract = load_contract()
        self.runner = OnnxPolicyRunner(self.onnx_path, contract=self.contract)
        self.prev_action = np.zeros(self.contract.num_joints, dtype=np.float32)

        self._joint_pos: np.ndarray | None = None
        self._joint_vel: np.ndarray | None = None
        self._imu_quat_wxyz: np.ndarray | None = None
        self._imu_ang_vel: np.ndarray | None = None
        self._cmd_vel = np.zeros(3, dtype=np.float32)
        self._last_cmd_time = None
        self._last_observation: np.ndarray | None = None
        self._joint_stamp: int | None = None
        self._imu_stamp: int | None = None
        self._last_processed_stamp: int | None = None

        self._disturbance_config = None
        self._noise: ObservationNoiseModel | None = None
        self._noise_active = False
        self._noise_configured = False
        self._noise_revision = 0
        self._noise_state_pub = None
        if self.enable_disturbances:
            self._disturbance_config = load_disturbance_config(
                self.disturbance_config_path or None
            )
            noise_spec = self._disturbance_config.axis("obs_noise_scale")
            self._noise = ObservationNoiseModel(
                self.contract,
                noise_spec.mapping["base_std"],
                seed=0,
                severity=0.0,
            )
            self._noise_state_pub = self.create_publisher(
                String, "/g1/obs_noise_state", 10
            )
            self.create_subscription(
                String,
                "/g1/obs_noise_cmd",
                self._on_obs_noise_cmd,
                10,
            )

        self._policy_obs_pub = self.create_publisher(
            Float64MultiArray, "/g1/policy_obs", 10
        )
        self._joint_cmd_pub = self.create_publisher(
            Float64MultiArray, "/g1/joint_cmd", 10
        )
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(
            JointState, "/g1/joint_states", self._on_joint_state, 10
        )
        self.create_subscription(Imu, "/g1/imu", self._on_imu, 10)
        self.create_service(Trigger, "/g1/reset_policy", self._on_reset_policy)

        self._timer = None
        if self.enable_timer:
            self._timer = self.create_timer(1.0 / self.control_rate_hz, self._on_timer)

        self.get_logger().info(
            "onnx_policy_node ready: "
            f"onnx_path={self.onnx_path}, "
            f"control_rate_hz={self.control_rate_hz:.1f}, "
            f"enable_timer={self.enable_timer}, "
            f"use_cmd_vel_timeout={self.use_cmd_vel_timeout}, "
            f"enable_disturbances={self.enable_disturbances}"
        )

    @property
    def last_observation(self) -> np.ndarray | None:
        if self._last_observation is None:
            return None
        return self._last_observation.copy()

    @property
    def noise_active(self) -> bool:
        return bool(self._noise_active)

    @property
    def noise_severity(self) -> float:
        return float(self._noise.severity) if self._noise is not None else 0.0

    def publish_noise_state(self, *, reset: bool = False) -> None:
        """Publish the policy-side observation-noise acknowledgement."""
        if self._noise_state_pub is None or self._noise is None:
            return
        telemetry = self._noise.to_telemetry()
        payload = {
            "source": "policy",
            "active": bool(self._noise_active),
            "configured": bool(self._noise_configured),
            "applied": bool(self._noise_configured),
            "reset": bool(reset),
            "axis": "obs_noise_scale" if self._noise_active else None,
            "severity": float(self._noise.severity),
            "seed": int(self._noise.seed),
            "revision": int(self._noise_revision),
            "effective_parameters": {
                "noise_scale": float(self._noise.severity),
                "base_std": telemetry["base_std"],
                "effective_std": telemetry["effective_std"],
                "sensor_dim": telemetry["sensor_dim"],
                "noise_space": telemetry["noise_space"],
                "steps_applied": telemetry["steps_applied"],
            },
        }
        self._noise_state_pub.publish(
            String(
                data=json.dumps(
                    payload, allow_nan=False, separators=(",", ":")
                )
            )
        )

    def reset_episode_state(self, *, publish: bool = True) -> None:
        """Clear previous action, cached sensor/stamp state, and noise RNG."""
        self.prev_action = np.zeros(
            self.contract.num_joints, dtype=np.float32
        )
        self._joint_pos = None
        self._joint_vel = None
        self._imu_quat_wxyz = None
        self._imu_ang_vel = None
        self._joint_stamp = None
        self._imu_stamp = None
        self._last_processed_stamp = None
        self._last_observation = None
        if self._noise is not None:
            self._noise.deactivate()
            self._noise.reset(seed=0)
        self._noise_active = False
        self._noise_configured = False
        self._noise_revision = 0
        if publish:
            self.publish_noise_state(reset=True)

    def _on_obs_noise_cmd(self, msg: String) -> None:
        if self._noise is None or self._disturbance_config is None:
            self.get_logger().warning(
                "ignoring /g1/obs_noise_cmd: disturbances are disabled"
            )
            return
        try:
            command = parse_disturbance_command(
                msg.data, self._disturbance_config
            )
        except ValueError as exc:
            self.get_logger().warning(
                f"rejecting invalid observation-noise command: {exc}"
            )
            return
        if command.is_clear:
            self._noise.deactivate()
            self._noise_active = False
            self._noise_configured = True
            self._noise_revision = (
                int(command.revision)
                if command.revision is not None
                else self._noise_revision + 1
            )
            self.publish_noise_state(reset=True)
            self.get_logger().info("observation noise cleared")
            return
        if command.axis != "obs_noise_scale":
            self.get_logger().warning(
                "rejecting non-noise disturbance on /g1/obs_noise_cmd: "
                f"{command.axis!r}"
            )
            return
        assert command.severity is not None
        spec = self._disturbance_config.axis("obs_noise_scale")
        severity = spec.quantize_severity(command.severity)
        self._noise.configure(severity, command.seed)
        self._noise_active = self._noise.active
        self._noise_configured = True
        self._noise_revision = (
            int(command.revision)
            if command.revision is not None
            else self._noise_revision + 1
        )
        self.publish_noise_state(reset=False)
        self.get_logger().info(
            "observation noise applied: "
            f"severity={self._noise.severity} seed={self._noise.seed} "
            f"active={self._noise_active}"
        )

    def _on_timer(self) -> None:
        # Process each synchronized joint-state/IMU snapshot exactly once.
        if (
            self._joint_stamp is None
            or self._imu_stamp is None
            or self._joint_stamp != self._imu_stamp
            or self._joint_stamp == self._last_processed_stamp
        ):
            return
        try:
            self.step_once()
        except Exception as exc:  # keep the graph alive; surface the failure
            self.get_logger().error(f"policy inference failed: {exc}")

    def _effective_cmd_vel(self) -> np.ndarray:
        if not self.use_cmd_vel_timeout:
            return self._cmd_vel
        if self._last_cmd_time is None:
            return np.zeros(3, dtype=np.float32)
        elapsed = (
            self.get_clock().now() - self._last_cmd_time
        ).nanoseconds / 1_000_000_000.0
        if elapsed > self.cmd_vel_timeout_sec:
            return np.zeros(3, dtype=np.float32)
        return self._cmd_vel

    def step_once(self) -> np.ndarray | None:
        """Run one inference if both joint state and IMU are available."""
        if (
            self._joint_pos is None
            or self._joint_vel is None
            or self._imu_quat_wxyz is None
            or self._imu_ang_vel is None
        ):
            return None

        projected_gravity = compute_projected_gravity(self._imu_quat_wxyz)
        command = self._effective_cmd_vel()
        observation = assemble_observation(
            self._imu_ang_vel,
            projected_gravity,
            command,
            self._joint_pos,
            self._joint_vel,
            self.prev_action,
            contract=self.contract,
        )
        # Observation noise is applied exactly once per inference on a copy of
        # the canonical observation, immediately before the ONNX call. This is
        # the same ObservationNoiseModel used by the lockstep evaluator.
        if self._noise_active and self._noise is not None:
            observation = self._noise.transform(observation)
        action = np.asarray(self.runner.predict(observation), dtype=np.float32)
        self.prev_action = action.copy()
        self._last_observation = observation.copy()
        self._last_processed_stamp = self._joint_stamp

        obs_msg = Float64MultiArray()
        obs_msg.data = [float(value) for value in observation]
        self._policy_obs_pub.publish(obs_msg)

        cmd_msg = Float64MultiArray()
        cmd_msg.data = [float(value) for value in action]
        self._joint_cmd_pub.publish(cmd_msg)
        return action

    def _on_cmd_vel(self, msg: Twist) -> None:
        command = np.array(
            [msg.linear.x, msg.linear.y, msg.angular.z], dtype=np.float64
        )
        if not np.all(np.isfinite(command)):
            self.get_logger().warning("ignoring non-finite /cmd_vel")
            return
        command = np.clip(command, CMD_VEL_LOWER, CMD_VEL_UPPER)
        self._cmd_vel = command.astype(np.float32)
        self._last_cmd_time = self.get_clock().now()

    def _on_joint_state(self, msg: JointState) -> None:
        if len(msg.name) != len(msg.position) or len(msg.name) != len(msg.velocity):
            self.get_logger().warning(
                "ignoring /g1/joint_states with mismatched name/position/velocity "
                "lengths"
            )
            return

        lookup = {name: index for index, name in enumerate(msg.name)}
        missing = [name for name in self.contract.joint_names if name not in lookup]
        if missing:
            self.get_logger().warning(
                "ignoring /g1/joint_states missing canonical joints: "
                + ", ".join(missing)
            )
            return

        try:
            positions = np.array(
                [msg.position[lookup[name]] for name in self.contract.joint_names],
                dtype=np.float64,
            )
            velocities = np.array(
                [msg.velocity[lookup[name]] for name in self.contract.joint_names],
                dtype=np.float64,
            )
        except (IndexError, TypeError) as exc:
            self.get_logger().warning(f"ignoring malformed /g1/joint_states: {exc}")
            return
        if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(velocities)):
            self.get_logger().warning(
                "ignoring /g1/joint_states containing non-finite values"
            )
            return

        new_stamp = int(msg.header.stamp.sec) * 1_000_000_000 + int(
            msg.header.stamp.nanosec
        )
        # A backwards simulation timestamp means the simulator reset. Clear
        # stale sensor caches, previous action, noise RNG, and the processed
        # stamp so timestamp-gated inference resumes instead of rejecting all
        # post-reset messages. This is the only automatic reset path.
        if self._joint_stamp is not None and new_stamp < self._joint_stamp:
            self.get_logger().info(
                "simulation timestamp rewound; resetting policy episode state"
            )
            self.reset_episode_state(publish=self.enable_disturbances)
        self._joint_pos = positions
        self._joint_vel = velocities
        self._joint_stamp = new_stamp

    def _on_imu(self, msg: Imu) -> None:
        quat = np.array(
            [
                msg.orientation.w,
                msg.orientation.x,
                msg.orientation.y,
                msg.orientation.z,
            ],
            dtype=np.float64,
        )
        ang_vel = np.array(
            [
                msg.angular_velocity.x,
                msg.angular_velocity.y,
                msg.angular_velocity.z,
            ],
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(quat))
        if norm < 1e-12:
            self.get_logger().warning("ignoring /g1/imu with zero quaternion")
            return
        if not np.all(np.isfinite(quat)) or not np.all(np.isfinite(ang_vel)):
            self.get_logger().warning("ignoring /g1/imu with non-finite values")
            return
        self._imu_quat_wxyz = quat
        self._imu_ang_vel = ang_vel
        self._imu_stamp = int(msg.header.stamp.sec) * 1_000_000_000 + int(
            msg.header.stamp.nanosec
        )

    def _on_reset_policy(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        del request
        self.reset_episode_state(publish=self.enable_disturbances)
        response.success = True
        response.message = (
            "policy previous action, cached sensor stamps, and noise RNG reset"
        )
        self.get_logger().info("policy state reset via /g1/reset_policy")
        return response

    def destroy_node(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._noise is not None:
            self._noise.deactivate()
            self._noise_active = False
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node: OnnxPolicyNode | None = None
    try:
        node = OnnxPolicyNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            try:
                node.destroy_node()
            except (KeyboardInterrupt, ExternalShutdownException):
                pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except (KeyboardInterrupt, ExternalShutdownException):
            pass


if __name__ == "__main__":
    main()
