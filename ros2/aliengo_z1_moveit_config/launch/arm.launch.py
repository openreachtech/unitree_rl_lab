"""Arm stack of the welding demo: robot_state_publisher + ros2_control + move_group (+ RViz).

doc/design/arm_moveit.md §3.0 (b). Two flavors:

  hardware:=mock   (M0) no simulator. mock_components echoes the arm commands back as state, and
                   joint_state_publisher adds the legs at the standing pose so the TF tree and
                   MoveIt's robot state are complete. Everything reads /joint_states.
  hardware:=isaac  (M1+) Isaac (scripts/ros2/play_ros2_arm.py) publishes every joint on
                   /sim/joint_states and takes the arm commands on /isaac_joint_commands.
                   robot_state_publisher and move_group read /sim/joint_states directly.

In both flavors joint_state_broadcaster's arm-only output is moved to /arm/joint_states, so it
never shadows the full joint state.

  ros2 launch aliengo_z1_moveit_config arm.launch.py                  # mock + RViz
  ros2 launch aliengo_z1_moveit_config arm.launch.py hardware:=isaac  # with Isaac
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from moveit_configs_utils import MoveItConfigsBuilder

# Standing pose of the legs (UNITREE_ALIENGO_Z1_CFG init_state), mock flavor only.
LEG_STAND = {}
for leg in ("FR", "FL", "RR", "RL"):
    LEG_STAND.update({f"{leg}_hip_joint": 0.0, f"{leg}_thigh_joint": 0.8, f"{leg}_calf_joint": -1.5})


def _launch(context):
    hardware = context.launch_configurations["hardware"]
    use_rviz = context.launch_configurations["rviz"] == "true"
    use_sim_time = hardware == "isaac"
    joint_states = "/sim/joint_states" if hardware == "isaac" else "/joint_states"

    moveit_config = (
        MoveItConfigsBuilder("aliengo_z1_weld", package_name="aliengo_z1_moveit_config")
        .robot_description(
            file_path=f"{FindPackageShare('aliengo_z1_description').perform(context)}/urdf/aliengo_z1_weld.urdf.xacro",
            mappings={"hardware": hardware},
        )
        .robot_description_semantic(file_path="config/aliengo_z1.srdf")
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .joint_limits(file_path="config/joint_limits.yaml")
        .trajectory_execution(file_path="config/moveit_controllers.yaml")
        .planning_pipelines(default_planning_pipeline="ompl", pipelines=["ompl", "pilz_industrial_motion_planner"])
        .pilz_cartesian_limits(file_path="config/pilz_cartesian_limits.yaml")
        .to_moveit_configs()
    )
    share = FindPackageShare("aliengo_z1_moveit_config").perform(context)
    sim_time = {"use_sim_time": use_sim_time}

    nodes = [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[moveit_config.robot_description, sim_time],
            remappings=[("joint_states", joint_states)],
        ),
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            parameters=[moveit_config.robot_description, f"{share}/config/ros2_controllers.yaml", sim_time],
            # Process-wide remap: applies to the controllers loaded inside this node too.
            remappings=[("/joint_states", "/arm/joint_states")],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            # On sim time the controller manager answers only once Isaac publishes /clock: wait for it.
            arguments=["joint_state_broadcaster", "arm_controller", "--controller-manager", "/controller_manager",
                       "--controller-manager-timeout", "120", "--service-call-timeout", "120"],
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            parameters=[
                moveit_config.to_dict(),
                sim_time,
                {
                    # The Pilz sequence (MoveGroupSequence) action and service.
                    "capabilities": "pilz_industrial_motion_planner/MoveGroupSequenceAction"
                    " pilz_industrial_motion_planner/MoveGroupSequenceService",
                    # No virtual joint: the robot root `base` is the planning frame.
                    "publish_robot_description_semantic": True,
                },
            ],
            remappings=[("joint_states", joint_states)],
            output="screen",
        ),
    ]
    if hardware == "mock":
        nodes.append(
            Node(
                package="joint_state_publisher",
                executable="joint_state_publisher",
                parameters=[{"source_list": ["/arm/joint_states"], "zeros": LEG_STAND, "rate": 50}],
            )
        )
    if use_rviz:
        nodes.append(
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", f"{share}/config/moveit.rviz"],
                parameters=[
                    moveit_config.robot_description,
                    moveit_config.robot_description_semantic,
                    moveit_config.robot_description_kinematics,
                    moveit_config.planning_pipelines,
                    moveit_config.joint_limits,
                    sim_time,
                ],
            )
        )
    return nodes


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("hardware", default_value="mock", description="mock | isaac"),
            DeclareLaunchArgument("rviz", default_value="true"),
            OpaqueFunction(function=_launch),
        ]
    )
