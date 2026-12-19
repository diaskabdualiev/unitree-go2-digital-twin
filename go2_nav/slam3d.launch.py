"""3D mapping for the Go2 twin with RTAB-Map, from the lidar cloud and the IMU.

    source ~/unitree-go2-digital-twin/go2_nav/env.sh
    ros2 launch ~/unitree-go2-digital-twin/go2_nav/slam3d.launch.py          # add rviz:=false for no window

Build a map (default): starts from an empty map, saves it to ~/.ros/rtabmap.db on Ctrl+C.
Copy that file somewhere to keep it: the next mapping run overwrites it.

Find the robot on a saved map, without changing the map (used by nav.launch.py):
    ... slam3d.launch.py localization:=true map:=/path/to/map.db [initial_pose:="x y z roll pitch yaw"]
Without initial_pose the robot is assumed to stand where the mapping run began.

Do not run together with slam.launch.py: both publish the map frame.

    /odom -> imu_from_odom.py -> /imu (orientation and turn rate only: keeps the map level)
    /lidar_points -> icp_odometry (scan-to-map ICP) -> TF icp_odom -> base_link, topic /icp_odom
                  -> rtabmap (graph SLAM, loop closures) -> TF map -> icp_odom, /cloud_map (3D), /map (2D)

The twin's exact position from /odom is not used here; the robot is localised by the lidar.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))

VOXEL = 0.1  # m, lidar cloud is downsampled to this before matching

# RTAB-Map's own parameters are strings.
ICP = {
    "frame_id": "base_link",
    "qos": 1,  # reliable: Nav2 listens to /icp_odom with reliable subscribers
    "approx_sync": False,
    "wait_for_transform": 0.2,
    "Icp/PointToPlane": "true",
    "Icp/Iterations": "10",
    "Icp/VoxelSize": str(VOXEL),
    "Icp/Epsilon": "0.001",
    "Icp/PointToPlaneK": "20",
    "Icp/PointToPlaneRadius": "0",
    "Icp/MaxTranslation": "3",
    "Icp/MaxCorrespondenceDistance": str(VOXEL * 10),
    "Icp/Strategy": "1",
    "Icp/OutlierRatio": "0.7",
}

ODOMETRY = {
    "odom_frame_id": "icp_odom",
    "expected_update_rate": 25.0,  # lidar is 10 Hz, stamps jitter
    "wait_imu_to_init": True,
    "deskewing": False,  # the simulated scan is instantaneous
    "Odom/ScanKeyFrameThr": "0.4",
    "OdomF2M/ScanSubtractRadius": str(VOXEL),
    "OdomF2M/ScanMaxSize": "15000",
    "OdomF2M/BundleAdjustment": "false",
    "Icp/CorrespondenceRatio": "0.01",
}

MAPPING = {
    "map_frame_id": "map",
    "subscribe_depth": False,
    "subscribe_rgb": False,
    "subscribe_odom_info": True,
    "subscribe_scan_cloud": True,
    "RGBD/ProximityMaxGraphDepth": "0",
    "RGBD/ProximityPathMaxNeighbors": "1",
    "RGBD/AngularUpdate": "0.05",
    "RGBD/LinearUpdate": "0.05",
    "Mem/NotLinkedNodesKept": "false",
    "Mem/STMSize": "30",
    "Reg/Strategy": "1",  # ICP only
    "Icp/CorrespondenceRatio": "0.2",  # minimum overlap to accept a loop closure
    # 3D map (/cloud_map) and its flat projection (/map)
    "RGBD/CreateOccupancyGrid": "true",
    "Grid/Sensor": "0",  # build from the lidar
    "Grid/3D": "true",
    "Grid/CellSize": str(VOXEL),
    "Grid/RangeMax": "20",
    "Grid/RayTracing": "true",
    "Grid/NormalsSegmentation": "true",  # floor = points with a near-vertical normal
    "Grid/MaxGroundAngle": "30",
    # Height is counted from the body (about 0.3 m above the floor). Without this limit the wall above
    # a doorway (2.1 m and up) lands on the flat map and the doorway looks closed.
    "Grid/MaxObstacleHeight": "1.5",
}


def launch_setup(context):
    localization = LaunchConfiguration("localization").perform(context).lower() == "true"
    database = os.path.expanduser(LaunchConfiguration("map").perform(context))
    initial_pose = LaunchConfiguration("initial_pose").perform(context).strip()

    mapping = dict(MAPPING, database_path=database)
    arguments = ["--ros-args", "--log-level", "warn"]
    if localization:
        mapping.update({
            "Mem/IncrementalMemory": "false",  # do not add to the map
            "Mem/InitWMWithAllNodes": "true",
            "RGBD/StartAtOrigin": "true",  # robot starts where mapping began, unless initial_pose is given
        })
        if initial_pose:
            mapping["initial_pose"] = initial_pose
    else:
        arguments.insert(0, "-d")  # start from an empty map

    remappings = [("scan_cloud", "/lidar_points"), ("odom", "/icp_odom"), ("imu", "/imu"),
                  ("scan", "/scan_not_used")]  # the flat /scan is for Nav2 only
    return [
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="lidar_mount",
            arguments=["--x", "0.1454", "--y", "0", "--z", "0.1331",
                       "--frame-id", "base_link", "--child-frame-id", "hesai_lidar"],
        ),
        ExecuteProcess(cmd=["python3", os.path.join(HERE, "imu_from_odom.py")], output="screen"),
        Node(
            package="rtabmap_odom",
            executable="icp_odometry",
            parameters=[ICP, ODOMETRY],
            remappings=remappings,
            arguments=["--ros-args", "--log-level", "warn"],
            output="screen",
        ),
        Node(
            package="rtabmap_slam",
            executable="rtabmap",
            parameters=[ICP, mapping],
            remappings=remappings,
            arguments=arguments,
            output="screen",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", os.path.join(HERE, "config", "go2_3d.rviz")],
            condition=IfCondition(LaunchConfiguration("rviz")),
            output="log",
        ),
    ]  # fmt: skip


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true", description="Open RViz."),
        DeclareLaunchArgument("localization", default_value="false",
                              description="true: find the robot on a saved map instead of building one."),
        DeclareLaunchArgument("map", default_value="~/.ros/rtabmap.db", description="Map database file."),
        DeclareLaunchArgument("initial_pose", default_value="",
                              description='Robot pose on the saved map at start: "x y z roll pitch yaw".'),
        OpaqueFunction(function=launch_setup),
    ])  # fmt: skip
