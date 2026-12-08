"""Aliengo+Z1 robot layer, sim flavor: TF + RKO-LIO.

Pairs with scripts/ros2/play_ros2_arm.py on the Isaac side:

  [Isaac] /clock /sim/joint_states /sim/imu /utlidar/cloud
     -> robot_state_publisher (welding URDF: legs, arm, base->lidar), fed by /sim/joint_states
     -> RKO-LIO on /utlidar/cloud + /sim/imu -> odom->base TF, /odometry/filtered

rsp:=false when aliengo_z1_moveit_config arm.launch.py hardware:=isaac runs too: it brings its
own robot_state_publisher on the same URDF and joint states.

  ros2 launch aliengo_z1_nav_bringup aliengo_z1_sim.launch.py
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    xacro = PathJoinSubstitution([FindPackageShare("aliengo_z1_description"), "urdf", "aliengo_z1_weld.urdf.xacro"])
    robot_desc = ParameterValue(Command(["xacro ", xacro, " hardware:=isaac"]), value_type=str)
    lio_launch = PathJoinSubstitution([FindPackageShare("rko_lio"), "launch", "odometry.launch.py"])
    lio_config = PathJoinSubstitution([FindPackageShare("aliengo_z1_nav_bringup"), "params", "rko_lio_aliengo_z1.yaml"])
    return LaunchDescription(
        [
            DeclareLaunchArgument("rsp", default_value="true", description="start robot_state_publisher"),
            SetParameter(name="use_sim_time", value=True),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="screen",
                parameters=[{"robot_description": robot_desc}],
                remappings=[("joint_states", "/sim/joint_states")],
                condition=IfCondition(LaunchConfiguration("rsp")),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource([lio_launch]),
                launch_arguments={"config_file": lio_config, "use_sim_time": "true"}.items(),
            ),
        ]
    )
