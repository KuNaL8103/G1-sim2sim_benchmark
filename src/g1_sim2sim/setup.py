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
    ],
    install_requires=[
        "numpy",
        "pydantic>=2",
        "PyYAML",
        "setuptools",
    ],
    zip_safe=True,
    maintainer="Kunal Dabbe",
    maintainer_email="kunaldabbe2003@gmail.com",
    description="Sim2sim robustness benchmark core for the 23-DoF Unitree G1.",
    license="Apache-2.0",
    entry_points={"console_scripts": []},
)
