from setuptools import setup

package_name = "ev3_arm_tools"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Team 1",
    maintainer_email="team1@example.com",
    description="Export MoveIt plans for the EV3 arm and load table obstacles.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "export_trajectory = ev3_arm_tools.trajectory_exporter:main",
            "load_obstacles = ev3_arm_tools.load_obstacles:main",
        ],
    },
)
