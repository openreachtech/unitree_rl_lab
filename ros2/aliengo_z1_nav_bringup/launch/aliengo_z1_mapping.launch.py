"""Map the environment by frontier exploration, stacking runs (doc/design/arm_moveit.md §7).

Isaac first (scripts/ros2/play_ros2_arm.py --env warehouse --spawn ...: every run from the SAME
spawn pose), then

  ros2 launch aliengo_z1_nav_bringup aliengo_z1_mapping.launch.py               # first run
  ros2 launch aliengo_z1_nav_bringup aliengo_z1_mapping.launch.py continue:=true # later runs

Composition (all sim time):
  aliengo_z1_sim.launch.py   robot_state_publisher + RKO-LIO
  mapping.launch.py          pointcloud_to_laserscan (-> /scan_raw) + slam_toolbox (continue: the saved graph)
  scan_fill                  /scan_raw -> /scan, "no return" = free out to 20 m (open hall)
  nav.launch.py [+5 s]       Nav2 with the Aliengo overlay
  vlfm_node [+6 s]           frontier exploration, no VLM (spins left: Phase1 turns right poorly)
  map_keeper                 snapshots the pose graph, promotes the last healthy one to `map` at
                             the end (Ctrl-C) or on a fall
  pose_check                 odom / map error against the sim's ground truth (pose_check:=false to skip)
  foxglove_bridge            with viz:=true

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


def _mapping(context):
    map_stem = context.launch_configurations["map"]
    cont = context.launch_configurations["continue"] == "true"
    if cont and not os.path.isfile(map_stem + ".posegraph"):
        raise RuntimeError(f"continue:=true but {map_stem}.posegraph does not exist")
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([pkg_launch("vlfm_nav_bringup", "mapping.launch.py")]),
            launch_arguments={
                "pointcloud_topic": "/utlidar/cloud_band",
                "base_frame": "base",
                "min_height": "-0.4",
                "max_height": "0.7",
                "use_sim_time": "true",
                "map_file_name": map_stem if cont else "",
                # scan_fill turns inf ("nothing in the band") into free space out to 20 m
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
            DeclareLaunchArgument("continue", default_value="false", description="continue the saved pose graph"),
            DeclareLaunchArgument("explore", default_value="true", description="start frontier exploration"),
            DeclareLaunchArgument("viz", default_value="false", description="start foxglove_bridge"),
            DeclareLaunchArgument("rsp", default_value="true"),
            DeclareLaunchArgument("pose_check", default_value="true", description="log odom/map error vs GT (sim)"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource([pkg_launch("aliengo_z1_nav_bringup", "aliengo_z1_sim.launch.py")]),
                launch_arguments={"rsp": LaunchConfiguration("rsp")}.items(),
            ),
            OpaqueFunction(function=_mapping),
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
            TimerAction(
                period=6.0,
                actions=[
                    Node(
                        package="vlfm_nav",
                        executable="vlfm_node",
                        name="vlfm",
                        output="screen",
                        parameters=[{"use_sim_time": True, "spin_speed": 0.45}],
                        condition=IfCondition(LaunchConfiguration("explore")),
                    ),
                ],
            ),
            Node(
                package="aliengo_z1_nav_bringup",
                executable="pose_check",
                name="pose_check",
                output="screen",
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(LaunchConfiguration("pose_check")),
            ),
            Node(
                package="aliengo_z1_nav_bringup",
                executable="map_keeper",
                name="map_keeper",
                output="screen",
                parameters=[{"use_sim_time": True, "map": LaunchConfiguration("map")}],
            ),
        ]
    )
