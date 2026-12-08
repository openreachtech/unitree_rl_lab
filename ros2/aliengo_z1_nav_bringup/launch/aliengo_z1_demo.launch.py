"""Welding demo stack (doc/design/arm_moveit.md M4): localize in the saved map, Nav2, MoveIt.

Isaac first, from the SAME spawn pose the map was made from, with the placeable workpieces:

  python scripts/ros2/play_ros2_arm.py --env warehouse --spawn -10 5 1.5708 --placeable

then this launch, then the state machine:

  ros2 launch aliengo_z1_nav_bringup aliengo_z1_demo.launch.py
  ros2 run weld_demo demo

Composition (all sim time):
  arm.launch.py hardware:=isaac   robot_state_publisher + ros2_control + move_group (no RViz)
  aliengo_z1_sim.launch.py        RKO-LIO (rsp:=false: the arm launch has it)
  mapping.launch.py               pointcloud_to_laserscan (-> /scan_raw) + slam_toolbox localization
                                  in the saved pose graph (map_start_at_dock: starts at its first node)
  scan_fill                       /scan_raw -> /scan
  nav.launch.py [+5 s]            Nav2 with the Aliengo overlay
  pose_check                      odom / map error against the sim's ground truth
  foxglove_bridge                 with viz:=true

If Isaac restarts, restart this launch too (/clock rolls back).
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

DEFAULT_MAP = os.path.expanduser("~/isaacsim/maps/aliengo_warehouse")


def pkg_launch(pkg, name):
    return PathJoinSubstitution([FindPackageShare(pkg), "launch", name])


def _localization(context):
    map_stem = context.launch_configurations["map"]
    if not os.path.isfile(map_stem + ".posegraph"):
        raise RuntimeError(f"{map_stem}.posegraph does not exist: make the map first (aliengo_z1_mapping.launch.py)")
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([pkg_launch("vlfm_nav_bringup", "mapping.launch.py")]),
            launch_arguments={
                "pointcloud_topic": "/utlidar/cloud_band",
                "base_frame": "base",
                "min_height": "-0.4",
                "max_height": "0.7",
                "use_sim_time": "true",
                "map_file_name": map_stem,
                "slam_mode": "localization",
                "laserscan_topic": "/scan_raw",
                "range_max": "30.0",
                "max_laser_range": "20.0",
            }.items(),
        ),
        Node(package="aliengo_z1_nav_bringup", executable="scan_fill", name="scan_fill", output="screen",
             parameters=[{"use_sim_time": True}]),
    ]


def generate_launch_description():
    nav_params = PathJoinSubstitution([FindPackageShare("aliengo_z1_nav_bringup"), "params", "nav2_aliengo_z1.yaml"])
    return LaunchDescription(
        [
            DeclareLaunchArgument("map", default_value=DEFAULT_MAP, description="map files stem (no extension)"),
            DeclareLaunchArgument("viz", default_value="false", description="start foxglove_bridge"),
            DeclareLaunchArgument("rviz", default_value="false", description="MoveIt RViz"),
            DeclareLaunchArgument("pose_check", default_value="true", description="log odom/map error vs GT (sim)"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource([pkg_launch("aliengo_z1_moveit_config", "arm.launch.py")]),
                launch_arguments={"hardware": "isaac", "rviz": LaunchConfiguration("rviz")}.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource([pkg_launch("aliengo_z1_nav_bringup", "aliengo_z1_sim.launch.py")]),
                launch_arguments={"rsp": "false"}.items(),
            ),
            OpaqueFunction(function=_localization),
            TimerAction(
                period=5.0,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource([pkg_launch("vlfm_nav_bringup", "nav.launch.py")]),
                        launch_arguments={"robot_params_file": nav_params, "use_sim_time": "true"}.items(),
                    )
                ],
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource([pkg_launch("vlfm_nav_bringup", "viz.launch.py")]),
                condition=IfCondition(LaunchConfiguration("viz")),
            ),
            Node(
                package="aliengo_z1_nav_bringup",
                executable="pose_check",
                name="pose_check",
                output="screen",
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(LaunchConfiguration("pose_check")),
            ),
        ]
    )
