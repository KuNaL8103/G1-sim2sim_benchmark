"""ROS 2 ONNX policy inference node for the G1 closed-loop Sim2Sim graph."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

from ..adapters import IsaacLabPolicyAdapter, PolicyStepContext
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
        policy_kind: str | None = None,
        external_policy_contract: str | None = None,
        allow_unverified_provenance: bool | None = None,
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
        add_override(
            "policy_kind",
            None if policy_kind is None else str(policy_kind),
        )
        add_override(
            "external_policy_contract",
            (
                None
                if external_policy_contract is None
                else str(Path(external_policy_contract).expanduser())
            ),
        )
        add_override(
            "allow_unverified_provenance",
            (
                None
                if allow_unverified_provenance is None
                else bool(allow_unverified_provenance)
            ),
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
        self.declare_parameter("policy_kind", "native")
        self.declare_parameter("external_policy_contract", "")
        self.declare_parameter("allow_unverified_provenance", False)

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
        self.policy_kind = str(self.get_parameter("policy_kind").value).strip().lower()
        self.external_policy_contract = str(
            self.get_parameter("external_policy_contract").value
        )
        self.allow_unverified_provenance = bool(
            self.get_parameter("allow_unverified_provenance").value
        )
        self.external_adapter: IsaacLabPolicyAdapter | None = None
        self._source_obs_pub = None
        self._twist_lin_vel: np.ndarray | None = None
        self._twist_stamp: int | None = None
        self._requires_base_lin_vel = False
        if self.policy_kind == "external":
            if not self.external_policy_contract:
                raise ValueError(
                    "policy_kind='external' requires external_policy_contract"
                )
            self.external_adapter = IsaacLabPolicyAdapter(
                self.onnx_path,
                self.external_policy_contract,
                target_contract=self.contract,
                allow_unverified_provenance=self.allow_unverified_provenance,
            )
            self.runner = self.external_adapter
            self._requires_base_lin_vel = any(
                term.name == "base_lin_vel"
                for term in self.external_adapter.external_contract.observations.terms
            )
            self._source_obs_pub = self.create_publisher(
                Float64MultiArray, "/g1/source_policy_obs", 10
            )
            self.create_subscription(
                TwistStamped,
                "/g1/pelvis_twist",
                self._on_pelvis_twist,
                10,
            )
        elif self.policy_kind == "native":
            self.runner = OnnxPolicyRunner(self.onnx_path, contract=self.contract)
        else:
            raise ValueError(
                f"unknown policy_kind {self.policy_kind!r}; expected 'native' or "
                "'external'"
            )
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
            f"enable_disturbances={self.enable_disturbances}, "
            f"policy_kind={self.policy_kind}"
        )

    @property
    def last_observation(self) -> np.ndarray | None:
        if self._last_observation is None:
            return None
        return self._last_observation.copy()

    @property
    def external_contract(self):
        if self.external_adapter is None:
            return None
        return self.external_adapter.external_contract

    @property
    def last_source_observation(self) -> np.ndarray | None:
        if self.external_adapter is None:
            return None
        source = self.external_adapter.last_source_observation
        return None if source is None else source.vector.copy()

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
        self._twist_lin_vel = None
        self._twist_stamp = None
        self._last_processed_stamp = None
        self._last_observation = None
        if self.external_adapter is not None:
            self.external_adapter.reset_episode()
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

    def _ros_context_is_active(self) -> bool:
        return bool(rclpy.ok() and self.context.ok())

    def _on_timer(self) -> None:
        # SIGINT may invalidate the rclpy context while a timer callback is
        # already queued. Do not infer/publish against a dead context.
        if not self._ros_context_is_active():
            return
        # Process each synchronized joint-state/IMU snapshot exactly once. An
        # external policy that declares base_lin_vel also requires a pelvis twist
        # from the same simulation timestamp.
        if (
            self._joint_stamp is None
            or self._imu_stamp is None
            or self._joint_stamp != self._imu_stamp
            or self._joint_stamp == self._last_processed_stamp
        ):
            return
        if self._requires_base_lin_vel and (
            self._twist_stamp is None
            or self._twist_stamp != self._joint_stamp
        ):
            return
        try:
            self.step_once()
        except Exception as exc:  # keep the graph alive; surface the failure
            if not self._ros_context_is_active():
                return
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
        if self._requires_base_lin_vel and (
            self._twist_lin_vel is None
            or self._twist_stamp is None
            or self._twist_stamp != self._joint_stamp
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
        if self.external_adapter is not None:
            context = PolicyStepContext(
                canonical_observation=observation,
                cmd_vel=command.astype(np.float64),
                joint_pos=self._joint_pos,
                joint_vel=self._joint_vel,
                base_quat_wxyz=self._imu_quat_wxyz,
                base_lin_vel_body=self._twist_lin_vel,
                base_ang_vel_body=self._imu_ang_vel,
                projected_gravity=projected_gravity,
                sim_time=(
                    float(self._joint_stamp) * 1e-9
                    if self._joint_stamp is not None
                    else None
                ),
            )
            action = np.asarray(
                self.external_adapter.predict_from_context(context),
                dtype=np.float32,
            )
        else:
            action = np.asarray(
                self.runner.predict(observation), dtype=np.float32
            )
        if action.shape != (self.contract.num_joints,):
            raise ValueError(
                f"policy action has shape {action.shape}, expected "
                f"({self.contract.num_joints},)"
            )
        if not np.all(np.isfinite(action)):
            raise ValueError("policy action contains non-finite values")
        self.prev_action = action.copy()
        self._last_observation = observation.copy()
        self._last_processed_stamp = self._joint_stamp

        obs_msg = Float64MultiArray()
        obs_msg.data = [float(value) for value in observation]
        self._policy_obs_pub.publish(obs_msg)
        if self._source_obs_pub is not None:
            source_observation = self.last_source_observation
            if source_observation is not None:
                source_msg = Float64MultiArray()
                source_msg.data = [
                    float(value) for value in source_observation
                ]
                self._source_obs_pub.publish(source_msg)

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

    def _on_pelvis_twist(self, msg: TwistStamped) -> None:
        linear = np.array(
            [msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(linear)):
            self.get_logger().warning(
                "ignoring /g1/pelvis_twist with non-finite values"
            )
            return
        self._twist_lin_vel = linear
        self._twist_stamp = int(msg.header.stamp.sec) * 1_000_000_000 + int(
            msg.header.stamp.nanosec
        )

    def _on_reset_policy(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        del request
        self.reset_episode_state(publish=self.enable_disturbances)
        response.success = True
        response.message = (
            "policy previous action, source-native actions/history, cached "
            "sensor/twist stamps, and noise RNG reset"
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
