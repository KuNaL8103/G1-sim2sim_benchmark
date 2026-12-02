from glob import glob

from setuptools import find_packages, setup

package_name = "g1_sim2sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test", "test.*"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/" + package_name + "/configs/contract",
            ["configs/contract/g1_23dof_contract.yaml"],
        ),
        ("share/" + package_name + "/configs/dr", glob("configs/dr/*.yaml")),
        (
            "share/" + package_name + "/configs/disturbances",
            glob("configs/disturbances/*.yaml"),
        ),
        (
            "share/" + package_name + "/configs/benchmark",
            glob("configs/benchmark/*.yaml"),
        ),
        (
            "share/" + package_name + "/configs/isaac_adapter",
            glob("configs/isaac_adapter/*.yaml"),
        ),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=[
        "mujoco>=3.2",
        "matplotlib>=3.8",
        "numpy",
        "onnx==1.17.0",
        "onnxruntime>=1.18",
        "pydantic>=2",
        "PyYAML",
        "scipy>=1.12",
        "setuptools",
        "torch>=2.0",
    ],
    zip_safe=True,
    maintainer="Kunal Dabbe",
    maintainer_email="kunaldabbe2003@gmail.com",
    description="Sim2sim robustness benchmark core for the 23-DoF Unitree G1.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "mujoco_sim_node = g1_sim2sim.ros_nodes.mujoco_sim_node:main",
            "onnx_policy_node = g1_sim2sim.ros_nodes.onnx_policy_node:main",
            "disturbance_injector_node = g1_sim2sim.ros_nodes.disturbance_injector_node:main",
            "g1_export_policies = g1_sim2sim.export.onnx_exporter:main",
            "g1_verify_parity = g1_sim2sim.parity.golden_trace:main",
            "g1_disturbance_smoke = g1_sim2sim.disturbances.smoke_eval:main",
            "g1_benchmark = g1_sim2sim.benchmark.cli:main",
            "g1_run_benchmark = g1_sim2sim.benchmark.ablation_cli:main",
            "g1_reference = g1_sim2sim.adapters.cli:main",
        ],
    },
)
