"""ROS 2 seven-axis disturbance controller and telemetry aggregator.

Command flow::

    /g1/disturbance_cmd (String JSON)
              │  validated exactly once by parse_disturbance_command
              ├──────────────► /g1/physics_disturbance_cmd ─► mujoco_sim_node
              └──────────────► /g1/obs_noise_cmd ──────────► onnx_policy_node

Both downstream nodes acknowledge on their own state topic. This node combines
those acknowledgements and publishes ``/g1/active_disturbance``. It never
subscribes to or republishes ``/g1/disturbance_cmd`` itself.

Only one axis is active at a time: each new apply command sends a clear to the
other side, and a global clear sends clear to both.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String

from ..disturbances import (
    DisturbanceCommand,
    DisturbanceConfig,
    load_disturbance_config,
    parse_disturbance_command,
)


class DisturbanceInjectorNode(Node):
    """Own the authoritative validated disturbance command interface."""

    def __init__(
        self,
        *,
        enable_timer: bool | None = None,
        disturbance_config_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        overrides = list(kwargs.pop("parameter_overrides", []) or [])

        def add_override(name: str, value: Any) -> None:
            nonlocal overrides
            if value is None:
                return
            overrides = [
                parameter for parameter in overrides if parameter.name != name
            ]
            overrides.append(Parameter(name, value=value))

        add_override("enable_timer", enable_timer)
        add_override("disturbance_config_path", disturbance_config_path)
        if overrides:
            kwargs["parameter_overrides"] = overrides

        super().__init__("disturbance_injector_node", **kwargs)

        self.declare_parameter("enable_timer", True)
        self.declare_parameter("disturbance_config_path", "")

        self.enable_timer = bool(self.get_parameter("enable_timer").value)
        self.config_path = str(
            self.get_parameter("disturbance_config_path").value
        )
        self.config: DisturbanceConfig = load_disturbance_config(
            self.config_path or None
        )

        self._revision = 0
        self._requested: DisturbanceCommand | None = None
        self._target: str | None = None  # "physics", "policy", or "clear"
        self._physics_state: dict[str, Any] | None = None
        self._policy_state: dict[str, Any] | None = None
        self._last_error: str | None = None

        self._physics_cmd_pub = self.create_publisher(
            String, "/g1/physics_disturbance_cmd", 10
        )
        self._policy_cmd_pub = self.create_publisher(
            String, "/g1/obs_noise_cmd", 10
        )
        self._active_pub = self.create_publisher(
            String, "/g1/active_disturbance", 10
        )

        self.create_subscription(
            String, "/g1/disturbance_cmd", self._on_command, 10
        )
        self.create_subscription(
            String,
            "/g1/physics_disturbance_state",
            self._on_physics_state,
            10,
        )
        self.create_subscription(
            String,
            "/g1/obs_noise_state",
            self._on_policy_state,
            10,
        )

        self._timer = None
        if self.enable_timer:
            self._timer = self.create_timer(1.0, self._on_active_timer)

        self.get_logger().info(
            "disturbance_injector_node ready: "
            f"{len(self.config.axes)} axes, enable_timer={self.enable_timer}"
        )

    def _publish_command(
        self,
        publisher: Any,
        command: DisturbanceCommand,
        revision: int,
    ) -> None:
        payload = command.to_relay_payload(revision=revision)
        publisher.publish(
            String(
                data=json.dumps(
                    payload, allow_nan=False, separators=(",", ":")
                )
            )
        )

    def _on_command(self, msg: String) -> None:
        try:
            command = parse_disturbance_command(msg.data, self.config)
        except ValueError as exc:
            self._last_error = str(exc)
            self.get_logger().warning(
                f"rejecting invalid /g1/disturbance_cmd: {exc}"
            )
            self._publish_active()
            return

        self._revision += 1
        self._requested = command
        self._last_error = None

        if command.is_clear:
            self._target = "clear"
            self._publish_command(self._physics_cmd_pub, command, self._revision)
            self._publish_command(self._policy_cmd_pub, command, self._revision)
            self.get_logger().info(
                f"disturbance clear relayed (revision {self._revision})"
            )
        elif command.axis == "obs_noise_scale":
            self._target = "policy"
            clear = DisturbanceCommand(command="clear")
            self._publish_command(self._physics_cmd_pub, clear, self._revision)
            self._publish_command(self._policy_cmd_pub, command, self._revision)
            self.get_logger().info(
                "observation-noise disturbance relayed to policy node "
                f"(severity={command.severity}, revision {self._revision})"
            )
        else:
            self._target = "physics"
            clear = DisturbanceCommand(command="clear")
            self._publish_command(self._physics_cmd_pub, command, self._revision)
            self._publish_command(self._policy_cmd_pub, clear, self._revision)
            self.get_logger().info(
                f"physics disturbance relayed to sim node: "
                f"axis={command.axis} severity={command.severity} "
                f"(revision {self._revision})"
            )

        self._publish_active()

    def _parse_ack(self, raw: str, source: str) -> dict[str, Any] | None:
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            self.get_logger().warning(f"ignoring malformed {source} ack: {exc}")
            return None
        if not isinstance(payload, dict):
            self.get_logger().warning(f"ignoring non-object {source} ack")
            return None
        return payload

    def _on_physics_state(self, msg: String) -> None:
        state = self._parse_ack(msg.data, "physics")
        if state is None:
            return
        self._physics_state = state
        # A reset acknowledgement is authoritative: it clears any pending
        # physics command. The other side may still be active (e.g. obs noise).
        if state.get("reset") and self._target == "physics":
            self._requested = None
            self._target = None
        self._publish_active()

    def _on_policy_state(self, msg: String) -> None:
        state = self._parse_ack(msg.data, "policy")
        if state is None:
            return
        self._policy_state = state
        if state.get("reset") and self._target == "policy":
            self._requested = None
            self._target = None
        self._publish_active()

    def _target_ack(self) -> dict[str, Any] | None:
        if self._target == "physics":
            return self._physics_state
        if self._target == "policy":
            return self._policy_state
        return None

    def _ros_context_is_active(self) -> bool:
        return bool(rclpy.ok() and self.context.ok())

    def _on_active_timer(self) -> None:
        if not self._ros_context_is_active():
            return
        try:
            self._publish_active()
        except Exception as exc:
            if not self._ros_context_is_active():
                return
            self.get_logger().error(
                f"active disturbance telemetry publish failed: {exc}"
            )

    def _publish_active(self) -> None:
        physics = self._physics_state
        policy = self._policy_state
        active_sources = [
            source
            for source, state in (("physics", physics), ("policy", policy))
            if state is not None and bool(state.get("active"))
        ]

        applied: bool | None = None
        status = "active" if active_sources else "inactive"
        if self._requested is not None:
            if self._target == "clear":
                applied = bool(
                    physics is not None
                    and not physics.get("active")
                    and policy is not None
                    and not policy.get("active")
                )
            elif self._target == "physics":
                applied = bool(
                    physics is not None
                    and physics.get("revision") == self._revision
                    and physics.get("applied") is True
                )
            elif self._target == "policy":
                applied = bool(
                    policy is not None
                    and policy.get("revision") == self._revision
                    and policy.get("applied") is True
                )
            status = "applied" if applied else "pending"

        target_ack = self._target_ack()
        active_ack = None
        for source in active_sources:
            active_ack = physics if source == "physics" else policy
            break

        # Prefer the explicitly requested side while an apply command is in
        # flight; the other side may still report its old axis until its clear
        # acknowledgement arrives. For a clear, active_ack (if any) is only a
        # transient and the requested clear remains authoritative.
        telemetry_source = None
        if (
            self._requested is not None
            and self._target in ("physics", "policy")
            and target_ack is not None
        ):
            telemetry_source = target_ack
        elif active_ack is not None:
            telemetry_source = active_ack
        elif target_ack is not None:
            telemetry_source = target_ack

        requested_payload: dict[str, Any] | None = None
        if self._requested is not None:
            if self._requested.is_clear:
                requested_payload = {"command": "clear"}
            else:
                requested_payload = {
                    "axis": self._requested.axis,
                    "severity": float(self._requested.severity or 0.0),
                    "seed": int(self._requested.seed),
                }

        axis = (
            telemetry_source.get("axis")
            if telemetry_source is not None
            else (self._requested.axis if self._requested else None)
        )
        severity = (
            telemetry_source.get("severity")
            if telemetry_source is not None
            else (
                float(self._requested.severity or 0.0)
                if self._requested
                else None
            )
        )
        seed = (
            telemetry_source.get("seed")
            if telemetry_source is not None
            else (self._requested.seed if self._requested else None)
        )

        payload = {
            "revision": int(self._revision),
            "status": status,
            "active": bool(active_sources),
            "applied": applied,
            "requested": requested_payload,
            "axis": axis,
            "severity": severity,
            "seed": seed,
            "sim_time": (
                physics.get("sim_time") if physics is not None else None
            ),
            "effective_parameters": (
                telemetry_source.get("effective_parameters")
                if telemetry_source is not None
                else None
            ),
            "pushes_applied": (
                telemetry_source.get("pushes_applied")
                if telemetry_source is not None
                else None
            ),
            "requested_delay_ms": (
                telemetry_source.get("requested_delay_ms")
                if telemetry_source is not None
                else None
            ),
            "effective_delay_ms": (
                telemetry_source.get("effective_delay_ms")
                if telemetry_source is not None
                else None
            ),
            "effective_timestep": (
                telemetry_source.get("effective_timestep")
                if telemetry_source is not None
                else None
            ),
            "effective_decimation": (
                telemetry_source.get("effective_decimation")
                if telemetry_source is not None
                else None
            ),
            "last_error": self._last_error,
            "physics": physics,
            "policy": policy,
        }
        self._active_pub.publish(
            String(
                data=json.dumps(
                    payload, allow_nan=False, separators=(",", ":")
                )
            )
        )

    def destroy_node(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node: DisturbanceInjectorNode | None = None
    try:
        node = DisturbanceInjectorNode()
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
