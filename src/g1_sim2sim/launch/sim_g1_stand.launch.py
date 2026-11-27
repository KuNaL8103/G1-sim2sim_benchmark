"""Launch the headless MuJoCo G1 node holding the standing PD pose."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            Node(
                package="g1_sim2sim",
                executable="mujoco_sim_node",
                name="mujoco_sim_node",
                output="screen",
                parameters=[
                    {
                        "control_rate_hz": 50.0,
                        "enable_timer": True,
                    }
                ],
            )
        ]
    )
