"""Robot-agnostic mapping stack (M2): point cloud -> /scan -> slam_toolbox -> /map.

Everything robot-specific arrives as launch arguments; a robot bringup package
(go2_nav_bringup, later anaguma_nav_bringup) supplies them from its config yaml.

  ros2 launch vlfm_nav_bringup mapping.launch.py \
      pointcloud_topic:=/utlidar/cloud base_frame:=base \
      min_height:=0.0 max_height:=0.5 use_sim_time:=true

map_file_name:=<path without extension> continues a serialized pose graph (slam_toolbox
serialize_map) instead of starting empty: the robot is assumed to start where that graph's first
node was (map_start_at_dock), so every run must start from the same pose. slam_mode:=localization
(with map_file_name) localizes in that graph without adding to it.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _slam(context, slam_params, base_frame, odom_frame, use_sim_time):
    extra = {}
    map_file = context.launch_configurations.get("map_file_name", "")
    if map_file:
        extra = {"map_file_name": map_file, "map_start_at_dock": True}
    localize = context.launch_configurations.get("slam_mode", "mapping") == "localization"
    if localize:
        if not map_file:
            raise RuntimeError("slam_mode:=localization needs map_file_name")
        extra["mode"] = "localization"
    max_laser = context.launch_configurations.get("max_laser_range", "")
    if max_laser:
        extra["max_laser_range"] = float(max_laser)
        extra["scan_buffer_maximum_scan_distance"] = float(max_laser)
    return [
        Node(
            package="slam_toolbox",
            executable="localization_slam_toolbox_node" if localize else "async_slam_toolbox_node",
            name="slam_toolbox",
            output="screen",
            parameters=[
                slam_params,
                {
                    "use_sim_time": use_sim_time,
                    "base_frame": base_frame,
                    "odom_frame": odom_frame,
                    **extra,
                },
            ],
        )
    ]


def generate_launch_description():
    pointcloud_topic = LaunchConfiguration("pointcloud_topic")
    base_frame = LaunchConfiguration("base_frame")
    odom_frame = LaunchConfiguration("odom_frame")
    min_height = LaunchConfiguration("min_height")
    max_height = LaunchConfiguration("max_height")
    use_sim_time = LaunchConfiguration("use_sim_time")

    slam_params = PathJoinSubstitution(
        [FindPackageShare("vlfm_nav_bringup"), "params", "slam_toolbox.yaml"]
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("pointcloud_topic"),
            DeclareLaunchArgument("base_frame"),
            DeclareLaunchArgument("odom_frame", default_value="odom"),
            DeclareLaunchArgument("min_height", description="scan band lower bound, in base_frame (m)"),
            DeclareLaunchArgument("max_height", description="scan band upper bound, in base_frame (m)"),
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            Node(
                package="pointcloud_to_laserscan",
                executable="pointcloud_to_laserscan_node",
                name="pointcloud_to_laserscan",
                output="screen",
                remappings=[("cloud_in", pointcloud_topic), ("scan", LaunchConfiguration("laserscan_topic"))],
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        # Flatten in the base frame: the band rides the body but stays
                        # body-relative, which is what the config's numbers mean.
                        "target_frame": base_frame,
                        "transform_tolerance": 0.05,
                        "min_height": min_height,
                        "max_height": max_height,
                        "angle_min": -3.14159,
                        "angle_max": 3.14159,
                        "angle_increment": 0.0087,  # 0.5 deg
                        "scan_time": 0.1,  # MID-360 full elevation sweep
                        "range_min": 0.2,
                        "range_max": ParameterValue(LaunchConfiguration("range_max"), value_type=float),
                        "use_inf": True,
                    }
                ],
            ),
            DeclareLaunchArgument("map_file_name", default_value="", description="pose graph to continue"),
            DeclareLaunchArgument(
                "laserscan_topic",
                default_value="/scan",
                description="pointcloud_to_laserscan output; slam_toolbox and Nav2 read /scan, so a robot"
                " layer that post-processes the scan points this elsewhere and republishes /scan",
            ),
            DeclareLaunchArgument("range_max", default_value="15.0", description="laser scan range_max (m)"),
            DeclareLaunchArgument("slam_mode", default_value="mapping", description="mapping | localization"),
            DeclareLaunchArgument("max_laser_range", default_value="", description="slam_toolbox override (m)"),
            OpaqueFunction(function=_slam, args=[slam_params, base_frame, odom_frame, use_sim_time]),
        ]
    )
