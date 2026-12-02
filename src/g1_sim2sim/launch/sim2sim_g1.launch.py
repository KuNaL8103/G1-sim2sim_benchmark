"""Launch the closed-loop MuJoCo + ONNX policy Sim2Sim graph."""

from __future__ import annotations

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _find_artifacts_dir() -> Path:
    override = os.environ.get("G1_ARTIFACTS_DIR")
    if override:
        return Path(override).expanduser()
    cwd = Path.cwd()
    for parent in (cwd, *cwd.parents):
        candidate = parent / "artifacts" / "policies"
        if candidate.is_dir():
            return candidate
    return cwd / "artifacts" / "policies"


def resolve_onnx_path(policy_variant: str, seed: str | int, onnx_path: str = "") -> str:
    """Resolve and validate the ONNX policy path for launch selection."""
    if onnx_path:
        candidate = Path(onnx_path).expanduser()
    else:
        candidate = _find_artifacts_dir() / f"{policy_variant}_seed{int(seed)}.onnx"
    resolved = candidate.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"ONNX policy not found: {resolved}")
    return str(resolved)


def generate_launch_description() -> LaunchDescription:
    policy_variant_arg = DeclareLaunchArgument(
        "policy_variant", default_value="full_dr"
    )
    seed_arg = DeclareLaunchArgument("seed", default_value="101")
    onnx_path_arg = DeclareLaunchArgument("onnx_path", default_value="")
    timeout_arg = DeclareLaunchArgument("use_cmd_vel_timeout", default_value="false")
    disturbances_arg = DeclareLaunchArgument(
        "enable_disturbances", default_value="false"
    )
    disturbance_config_arg = DeclareLaunchArgument(
        "disturbance_config", default_value=""
    )
    policy_kind_arg = DeclareLaunchArgument("policy_kind", default_value="native")
    external_contract_arg = DeclareLaunchArgument(
        "external_policy_contract", default_value=""
    )
    allow_unverified_arg = DeclareLaunchArgument(
        "allow_unverified_provenance", default_value="false"
    )

    def launch_setup(context):
        policy_variant = LaunchConfiguration("policy_variant").perform(context)
        seed = LaunchConfiguration("seed").perform(context)
        onnx_path = LaunchConfiguration("onnx_path").perform(context)
        timeout_value = (
            LaunchConfiguration("use_cmd_vel_timeout").perform(context).strip().lower()
        )
        disturbances_value = (
            LaunchConfiguration("enable_disturbances")
            .perform(context)
            .strip()
            .lower()
        )
        disturbance_config = LaunchConfiguration("disturbance_config").perform(
            context
        )
        enable_disturbances = disturbances_value in ("true", "1", "yes", "on")
        policy_kind = (
            LaunchConfiguration("policy_kind").perform(context).strip().lower()
        )
        external_contract = LaunchConfiguration(
            "external_policy_contract"
        ).perform(context)
        allow_unverified = (
            LaunchConfiguration("allow_unverified_provenance")
            .perform(context)
            .strip()
            .lower()
            in ("true", "1", "yes", "on")
        )
        if policy_kind == "external":
            if not onnx_path:
                raise ValueError(
                    "policy_kind:=external requires an absolute onnx_path"
                )
            if not external_contract:
                raise ValueError(
                    "policy_kind:=external requires external_policy_contract"
                )
            resolved_onnx = str(Path(onnx_path).expanduser().resolve())
            if not Path(resolved_onnx).is_file():
                raise FileNotFoundError(f"ONNX policy not found: {resolved_onnx}")
        elif policy_kind == "native":
            resolved_onnx = resolve_onnx_path(policy_variant, seed, onnx_path)
        else:
            raise ValueError(
                f"unknown policy_kind {policy_kind!r}; expected native or external"
            )

        nodes = [
            Node(
                package="g1_sim2sim",
                executable="mujoco_sim_node",
                name="mujoco_sim_node",
                output="screen",
                parameters=[
                    {
                        "control_rate_hz": 50.0,
                        "enable_timer": True,
                        "enable_disturbances": enable_disturbances,
                        "disturbance_config_path": disturbance_config,
                    }
                ],
            ),
            Node(
                package="g1_sim2sim",
                executable="onnx_policy_node",
                name="onnx_policy_node",
                output="screen",
                parameters=[
                    {
                        "onnx_path": resolved_onnx,
                        "control_rate_hz": 50.0,
                        "enable_timer": True,
                        "use_cmd_vel_timeout": timeout_value
                        in ("true", "1", "yes", "on"),
                        "cmd_vel_timeout_sec": 0.5,
                        "enable_disturbances": enable_disturbances,
                        "disturbance_config_path": disturbance_config,
                        "policy_kind": policy_kind,
                        "external_policy_contract": external_contract,
                        "allow_unverified_provenance": allow_unverified,
                    }
                ],
            ),
        ]
        if enable_disturbances:
            nodes.append(
                Node(
                    package="g1_sim2sim",
                    executable="disturbance_injector_node",
                    name="disturbance_injector_node",
                    output="screen",
                    parameters=[
                        {
                            "enable_timer": True,
                            "disturbance_config_path": disturbance_config,
                        }
                    ],
                )
            )
        return nodes

    return LaunchDescription(
        [
            policy_variant_arg,
            seed_arg,
            onnx_path_arg,
            timeout_arg,
            disturbances_arg,
            disturbance_config_arg,
            policy_kind_arg,
            external_contract_arg,
            allow_unverified_arg,
            OpaqueFunction(function=launch_setup),
        ]
    )
