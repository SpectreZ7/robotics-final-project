"""Show the URDF in RViz with sliders for the joints (no MoveIt).

    ros2 launch ev3_arm_description display.launch.py L1:=0.12 L2:=0.10
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

BODY_ARGS = {"L1": "0.12", "L2": "0.10", "link2_bend": "0.0"}


def generate_launch_description():
    pkg = FindPackageShare("ev3_arm_description")
    xacro_file = PathJoinSubstitution([pkg, "urdf", "ev3_arm.urdf.xacro"])

    cmd = ["xacro ", xacro_file]
    for name in BODY_ARGS:
        cmd += [f" {name}:=", LaunchConfiguration(name)]
    robot_description = ParameterValue(Command(cmd), value_type=str)

    return LaunchDescription(
        [DeclareLaunchArgument(n, default_value=v) for n, v in BODY_ARGS.items()]
        + [
            Node(package="robot_state_publisher", executable="robot_state_publisher",
                 parameters=[{"robot_description": robot_description}]),
            Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui"),
            Node(package="rviz2", executable="rviz2",
                 arguments=["-d", PathJoinSubstitution([pkg, "rviz", "display.rviz"])]),
        ]
    )
