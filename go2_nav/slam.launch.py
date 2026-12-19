"""Mapping for the Go2 twin: coordinate frames + flat scan from the lidar cloud + slam_toolbox.

    source ~/unitree-go2-digital-twin/go2_nav/env.sh
    ros2 launch ~/unitree-go2-digital-twin/go2_nav/slam.launch.py            # add rviz:=false for no window
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true", description="Open RViz."),
        ExecuteProcess(cmd=["python3", os.path.join(HERE, "tf_from_odom.py")], output="screen"),
        Node(
            package="pointcloud_to_laserscan",
            executable="pointcloud_to_laserscan_node",
            name="pointcloud_to_laserscan",
            parameters=[os.path.join(HERE, "config", "scan.yaml")],
            remappings=[("cloud_in", "/lidar_points"), ("scan", "/scan")],
            output="screen",
        ),
        Node(
            package="slam_toolbox",
            executable="async_slam_toolbox_node",
            name="slam_toolbox",
            parameters=[os.path.join(HERE, "config", "slam.yaml"), {"use_lifecycle_manager": False}],
            output="screen",
        ),
        ExecuteProcess(cmd=[os.path.join(HERE, "activate_node.sh"), "/slam_toolbox"], output="screen"),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", os.path.join(HERE, "config", "go2.rviz")],
            condition=IfCondition(LaunchConfiguration("rviz")),
            output="log",
        ),
    ])  # fmt: skip
