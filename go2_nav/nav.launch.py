"""Navigation for the Go2 twin on a saved 3D map: click a goal in RViz, the robot walks there.

    source ~/unitree-go2-digital-twin/go2_nav/env.sh
    ros2 launch ~/unitree-go2-digital-twin/go2_nav/nav.launch.py

The twin and go2_ctrl must be running, with the robot standing on the walking policy (keys 1, then 2).

    RTAB-Map (localization on the saved map) -> TF map -> icp_odom -> base_link, /map
    /lidar_points -> flat scan in the level frame -> /scan -> obstacle layers
    Nav2: planner -> MPPI controller -> velocity smoother -> /cmd_vel -> go2_ctrl

Arguments: map:=<database file>  initial_pose:="x y z roll pitch yaw"  rviz:=false
If the robot is not where initial_pose says, set it in RViz with "2D Pose Estimate".
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(HERE, "config", "nav2.yaml")
SERVERS = ["controller_server", "planner_server", "behavior_server", "velocity_smoother", "bt_navigator"]


def generate_launch_description():
    quiet = ["--ros-args", "--log-level", "warn"]
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true", description="Open RViz."),
        DeclareLaunchArgument("map", default_value=os.path.join(HERE, "maps", "warehouse_3d.db")),
        # Default: where the twin spawns the robot in the warehouse, expressed on maps/warehouse_3d.db
        # (that map was started elsewhere, so its origin is not the spawn point).
        # For a map whose recording began at the spawn point pass initial_pose:="".
        DeclareLaunchArgument("initial_pose", default_value="11.08 -5.24 0.22 0 0 1.571",
                              description='Robot pose on the map at start: "x y z roll pitch yaw".'),
        # In a group, so that rviz:=false meant for the included file does not switch off RViz below.
        GroupAction([IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(HERE, "slam3d.launch.py")),
            launch_arguments={
                "localization": "true",
                "rviz": "false",
                "map": LaunchConfiguration("map"),
                "initial_pose": LaunchConfiguration("initial_pose"),
            }.items(),
        )]),
        ExecuteProcess(cmd=["python3", os.path.join(HERE, "level_frame.py")], output="screen"),
        Node(
            package="pointcloud_to_laserscan",
            executable="pointcloud_to_laserscan_node",
            name="pointcloud_to_laserscan",
            parameters=[os.path.join(HERE, "config", "scan3d.yaml")],
            remappings=[("cloud_in", "/lidar_points"), ("scan", "/scan")],
            output="screen",
        ),
        Node(package="nav2_controller", executable="controller_server", parameters=[PARAMS],
             remappings=[("cmd_vel", "cmd_vel_nav")], arguments=quiet, output="screen"),
        Node(package="nav2_planner", executable="planner_server", parameters=[PARAMS],
             arguments=quiet, output="screen"),
        Node(package="nav2_behaviors", executable="behavior_server", parameters=[PARAMS],
             remappings=[("cmd_vel", "cmd_vel_nav")], arguments=quiet, output="screen"),
        Node(package="nav2_bt_navigator", executable="bt_navigator", parameters=[PARAMS],
             arguments=quiet, output="screen"),
        Node(package="nav2_velocity_smoother", executable="velocity_smoother", parameters=[PARAMS],
             remappings=[("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel")],
             arguments=quiet, output="screen"),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
             parameters=[{"autostart": True, "node_names": SERVERS, "bond_timeout": 10.0}], output="screen"),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", os.path.join(HERE, "config", "go2_nav.rviz")],
            condition=IfCondition(LaunchConfiguration("rviz")),
            output="log",
        ),
    ])  # fmt: skip
