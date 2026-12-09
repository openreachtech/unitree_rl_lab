"""Isaac side of the Aliengo+Z1 welding demo: walking legs, the arm under MoveIt 2.

doc/design/arm_moveit.md §3, §6, §8. Two modes, switched by /sim/mode (§6):
  walk  the legs run an Aliengoz1-Locomotion policy (legs only, blind MLP) on /cmd_vel. Phase1
        (flat ground) by default: it walks from 0.15 m/s and stops repeatably, Phase2 (rough) not
        below ~0.3 m/s (doc/design/arm_moveit.md §12.2)
  work  the policy stops, the legs PD-hold its last targets and the trunk is clamped where it
        settled by a stiff PID wrench toward that pose (F1; trunk within ~0.3 mm / 0.2 mrad while
        welding)
The Z1 follows the joint targets ros2_control sends in both modes. --f0 instead spawns the trunk
fixed to the world (fix_root_link, M1/M2) and has no policy. Pair with

    ros2 launch aliengo_z1_moveit_config arm.launch.py hardware:=isaac     # system ROS shell

Publishes (Isaac's bundled rclpy, py3.11 -- standard messages only):
  /clock               rosgraph_msgs/Clock          sim time; the ROS side runs use_sim_time
  /sim/joint_states    sensor_msgs/JointState       legs 12 + arm 6, position + velocity
  /sim/tcp_pose        geometry_msgs/PoseStamped    torch TCP in `base` (GT; evaluation only)
  /sim/target_pose     geometry_msgs/PoseStamped    workpiece frame W in `base` (GT; stands in for
                                                    the close-range perception, §5.2) -- with --target
  /sim/imu             sensor_msgs/Imu              trunk orientation, angular velocity, acceleration
  /sim/gt_odom         nav_msgs/Odometry            trunk pose/twist in the world (GT; evaluation only)
  /sim/mode_state      std_msgs/String              walk / settling / work / fallen (transient local)
Subscribes:
  /isaac_joint_commands  sensor_msgs/JointState     arm position targets (TopicBasedSystem)
  /sim/torch             std_msgs/Bool              torch on: the TCP path is drawn as the bead
  /cmd_vel               geometry_msgs/Twist        walk velocity, clamped to the training range, 0 after
                                                    --cmd_timeout s without a message
  /sim/mode              std_msgs/String            walk / work. work waits for the trunk to settle
                                                    (cmd 0) before pinning; walk needs the arm folded
  /sim/place_target      std_msgs/String            with --placeable: JSON {"kind": "line"|"square"|
                                                    "circle"|"none", "x", "y", "yaw"} -- table + workpiece W
                                                    at world (x, y, table top), yaw; the others parked (M4)
  /sim/reset             std_msgs/String            "stand": the trunk upright where it is, legs at the
                                                    default pose, walk (after a fall, §13)

--target spawns a table and a workpiece (ros2/weld_demo/weld_demo/workpieces.py, the same
definition the ROS side plans with) --target_dist in front of the robot. --placeable instead spawns
one set per kind as kinematic bodies, parked under the floor until /sim/place_target moves one in;
the MID-360 then sees it too (its raycast mesh is rebuilt with the placed shapes).

The robot is the welding flavor of the URDF (gripper -> torch, arm joint friction zeroed), made by
scripts/tools/build_aliengo_z1_ros_description.py. The arm holds its targets with the PD of
UNITREE_ALIENGO_Z1_CFG plus gravity compensation (PhysX's generalized gravity forces as a
feed-forward joint torque): kp 100 alone sags joint2 by ~0.05 rad, centimeters at the TCP.

    python scripts/ros2/play_ros2_arm.py                     # flat ground
    python scripts/ros2/play_ros2_arm.py --env warehouse     # Isaac's Simple_Warehouse

Run from the default shell (env_isaaclab venv) WITHOUT a system ROS sourced; both sides meet over
FastDDS on the same ROS_DOMAIN_ID.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import importlib.util
import os
import sys

# --- bundled-ROS environment, set by re-exec (same as play_ros2.py on feat/vlfm) ------------
# The bridge's Humble libraries resolve through LD_LIBRARY_PATH, which the loader reads once at
# process start, so prepare the environment and exec ourselves.
_spec = importlib.util.find_spec("isaacsim")
_ros2_lib = os.path.join(os.path.dirname(_spec.origin), "exts", "isaacsim.ros2.bridge", "humble", "lib")
if _ros2_lib not in os.environ.get("LD_LIBRARY_PATH", ""):
    _env = dict(os.environ)
    _env["ROS_DISTRO"] = "humble"
    _env["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
    _env["LD_LIBRARY_PATH"] = (_env.get("LD_LIBRARY_PATH", "") + ":" + _ros2_lib).lstrip(":")
    print("[INFO] Re-exec with the bundled ROS 2 (humble, FastDDS) environment.")
    os.execve(sys.executable, [sys.executable] + sys.argv, _env)
# ---------------------------------------------------------------------------------------------

from isaaclab.app import AppLauncher

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WELD_URDF = os.path.join(
    REPO_ROOT, "ros2", "aliengo_z1_description", "urdf", "generated", "aliengo_z1_weld_body_isaac.urdf"
)
sys.path.insert(0, os.path.join(REPO_ROOT, "ros2", "weld_demo"))
from weld_demo import workpieces as wpc  # noqa: E402  (pure Python, shared with the ROS side)

parser = argparse.ArgumentParser(description="Aliengo+Z1 welding arm, bridged to ROS 2 (base fixed).")
parser.add_argument("--env", choices=["flat", "warehouse"], default="flat")
parser.add_argument(
    "--warehouse_usd",
    default="Environments/Simple_Warehouse/full_warehouse.usd",
    help="Relative to ISAAC_NUCLEUS_DIR, or an absolute path/URL.",
)
parser.add_argument("--spawn", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "YAW"))
parser.add_argument("--target", choices=["none"] + list(wpc.MAKERS), default="none", help="Workpiece to spawn.")
parser.add_argument("--placeable", action="store_true", help="All kinds, moved by /sim/place_target (M4).")
parser.add_argument("--table_height", type=float, default=wpc.TABLE_HEIGHT, help="Table top above the ground (m).")
parser.add_argument(
    "--target_dist", type=float, default=0.50, help="Workpiece origin W ahead of `base` along its heading (m)."
)
parser.add_argument("--target_yaw", type=float, default=0.0, help="Workpiece yaw relative to the robot (rad).")
parser.add_argument("--no_gravity_comp", action="store_true", help="Arm PD only (to see the sag).")
parser.add_argument("--state_hz", type=float, default=200.0, help="/sim/joint_states rate (<= physics rate).")
parser.add_argument("--no_realtime", action="store_true", help="Do not pace the loop to wall time.")
parser.add_argument("--f0", action="store_true", help="Trunk fixed to the world from spawn, no policy (M1/M2).")
parser.add_argument("--mode", choices=["walk", "work"], default="walk", help="Mode at start (not with --f0).")
parser.add_argument(
    "--work_pose",
    choices=["crouch", "clamp"],
    default="crouch",
    help="WORK: fold the legs and sit (crouch), or stand and clamp the trunk with a wrench (clamp, M3/M4).",
)
parser.add_argument(
    "--policy",
    default="logs/rsl_rl/aliengoz1_locomotion_phase1/2026-11-08_00-34-00/exported/policy.pt",
    help="TorchScript leg policy (Aliengoz1-Locomotion-Phase1/2 export), relative to the repo root or absolute.",
)
parser.add_argument("--cmd_timeout", type=float, default=0.5, help="/cmd_vel older than this (s) -> zero.")
parser.add_argument(
    "--min_walk_speed",
    type=float,
    default=0.15,
    help="A nonzero /cmd_vel slower than this (linear norm) is scaled up to it, direction kept: the"
    " Phase1 policy stands still at 0.1 m/s and walks from 0.15 (§12.2). 0 disables.",
)
parser.add_argument(
    "--min_walk_wz",
    type=float,
    default=0.3,
    help="Same for a turn in place (linear ~0): Phase1 barely turns right below 0.3 rad/s. 0 disables.",
)
parser.add_argument("--no_lidar", action="store_true", help="No MID-360 (no /utlidar/cloud).")
parser.add_argument(
    "--cloud_z_band",
    type=float,
    nargs=2,
    default=(0.06, 0.85),
    metavar=("MIN", "MAX"),
    help="World-z band (m) of /utlidar/cloud_band, the pointcloud_to_laserscan input (gravity-aligned,"
    " as feat/vlfm play_ros2.py). Floor 0.06 m: the warehouse floor is flat and the Phase1 policy"
    " steps over nothing -- at 0.15 it walked into low clutter Nav2 could not see and fell (M3).",
)
parser.add_argument("--cloud_accum_steps", type=int, default=5, help="50 Hz scans per cloud (5 = 10 Hz).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import math
import time

import torch

from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.ros2.bridge")  # bundled py3.11 Humble; before `import rclpy`

import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState, PointCloud2, PointField
from std_msgs.msg import Bool, String

import isaaclab.sim as sim_utils
import json

import numpy as np

from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import (
    axis_angle_from_quat,
    combine_frame_transforms,
    euler_xyz_from_quat,
    quat_apply_inverse,
    quat_conjugate,
    quat_mul,
    quat_from_euler_xyz,
    subtract_frame_transforms,
)

from unitree_rl_lab.assets.robots.unitree import UNITREE_ALIENGO_Z1_CFG
from unitree_rl_lab.sensors import LivoxPatternCfg, RollingLivoxSensorCfg

ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
# link06 -> tcp, as in build_aliengo_z1_ros_description.py: flange 0.051 + torch 0.20 + stick-out
# 0.015 along link06 +x, then rotated so tcp z is the torch axis. The importer merges the fixed
# torch/tcp links into link06, so the TCP is recomputed here.
TCP_OFFSET = (0.051 + 0.20 + 0.015, 0.0, 0.0)
TCP_RPY = (0.0, math.pi / 2, 0.0)
FOLDED = [0.0, 0.2, -0.2, 0.0, 0.0, 0.0]  # same as weld_demo.moveit_client.FOLDED
PHYSICS_DT = 0.005
DECIMATION = 4  # policy at 50 Hz, as in training
RENDER_EVERY = 4
# Aliengoz1-Locomotion (locomotion_env_cfg.py): command limit ranges (Phase2's, inside Phase1's
# 1.5 / 0.8 / 1.2), history, scales -- the same for both phases.
CMD_LIMITS = ((-1.2, 1.2), (-0.7, 0.7), (-1.2, 1.2))
HISTORY = 5
ACTION_SCALE = 0.25
# Settling before the trunk is pinned (WALK -> WORK).
SETTLE_LIN, SETTLE_ANG, SETTLE_HOLD, SETTLE_MAX = 0.03, 0.05, 0.5, 4.0  # m/s, rad/s, s, s
# Crouch (--work_pose crouch): the policy stops, the leg targets blend to the folded pose (feet under
# the hips, trunk ~0.13 m up) and back, at stiffer leg gains (at the policy's Kp 40 the folded legs
# sank to the knees and the robot rolled over standing up).
CROUCH_THIGH, CROUCH_CALF = 1.3, -2.6  # rad (calf limit -2.775)
CROUCH_TIME = 1.5  # s
CROUCH_KP, CROUCH_KD = 150.0, 4.0
# F1 clamp on the trunk (world-frame PID wrench): N/m, N s/m, N/(m s); N m/rad, N m s/rad,
# N m/(rad s). The gains are applied explicitly once per physics step, so P and D stay well below
# the step's stability limit (2e4 / 300 on rotation diverged); the integral removes what the arm's
# reaction would leave as a steady offset. Rotation at K 2e3 / D 10 (was 5e3 / 40): explicit
# damping is stable for D dt / I < 2 and the trunk alone has I_roll = 0.052 kg m^2 (40 -> 3.8, held
# only with the legs' help). The trunk still stays within ~0.5 mrad while welding (M4).
PIN_K_LIN, PIN_D_LIN, PIN_I_LIN = 5.0e4, 600.0, 2.0e5
PIN_K_ROT, PIN_D_ROT, PIN_I_ROT = 2.0e3, 10.0, 1.0e4
PIN_GIVE_UP = 0.03, 0.15  # m, rad: the clamp is not holding (diverging or pushed): release it


def log(msg: str) -> None:
    """Kit replaces sys.stdout once the app is up and plain print() never reaches the console."""
    sys.__stdout__.write(msg + "\n")
    sys.__stdout__.flush()


def robot_cfg() -> ArticulationCfg:
    """UNITREE_ALIENGO_Z1_CFG with the torch instead of the gripper (trunk fixed with --f0)."""
    base = UNITREE_ALIENGO_Z1_CFG
    if not os.path.isfile(WELD_URDF):
        raise FileNotFoundError(f"{WELD_URDF} missing: run scripts/tools/build_aliengo_z1_ros_description.py")
    spawn = base.spawn.replace(asset_path=WELD_URDF, fix_base=args_cli.f0)
    joint_pos = {k: v for k, v in base.init_state.joint_pos.items() if k != "jointGripper"}
    actuators = {k: v for k, v in base.actuators.items() if k != "gripper"}
    x, y, yaw = args_cli.spawn
    q = quat_from_euler_xyz(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(yaw))
    init = base.init_state.replace(pos=(x, y, base.init_state.pos[2]), rot=tuple(q.tolist()), joint_pos=joint_pos)
    return base.replace(prim_path="{ENV_REGEX_NS}/Robot", spawn=spawn, init_state=init, actuators=actuators)


class LegPolicy:
    """The Aliengoz1-Locomotion-Phase1/2 policy outside its env: rebuilds the 273-d observation
    (locomotion_env_cfg.ObservationsCfg.PolicyCfg, without noise) and applies the 12 leg actions.

    Terms, each with HISTORY steps oldest first (Isaac Lab's CircularBuffer) except the command:
    base_ang_vel*0.2 (3), projected_gravity (3), velocity command (3), joint_pos_rel legs+arm (18),
    joint_vel_rel legs+arm *0.05 (18), last_action (12)."""

    def __init__(self, robot, path: str, device: str):
        self.robot = robot
        self.net = torch.jit.load(path, map_location=device).eval()
        names = robot.data.joint_names
        # Same native-order regex matches as the training env (preserve_order=False).
        self.leg_ids = [i for i, n in enumerate(names) if n.endswith(("_hip_joint", "_thigh_joint", "_calf_joint"))]
        self.obs_ids = [i for i, n in enumerate(names) if i in self.leg_ids or n in ARM_JOINTS]
        assert len(self.leg_ids) == 12 and len(self.obs_ids) == 18, names
        self.default = robot.data.default_joint_pos[:, self.leg_ids]
        self.action = torch.zeros(1, 12, device=device)
        self.hist: list[torch.Tensor] | None = None

    def _terms(self, cmd: torch.Tensor) -> list[torch.Tensor]:
        d = self.robot.data
        return [
            d.root_ang_vel_b * 0.2,
            d.projected_gravity_b,
            cmd,
            d.joint_pos[:, self.obs_ids] - d.default_joint_pos[:, self.obs_ids],
            (d.joint_vel[:, self.obs_ids] - d.default_joint_vel[:, self.obs_ids]) * 0.05,
            self.action,
        ]

    def restart(self) -> None:
        """As after an env reset: history refilled from the next observation; the last action is
        the one that would hold the current leg pose, so the first target does not jump."""
        self.action = (self.robot.data.joint_pos[:, self.leg_ids] - self.default) / ACTION_SCALE
        self.hist = None

    @torch.no_grad()
    def step(self, cmd: torch.Tensor) -> torch.Tensor:
        """One 50 Hz step: returns the 12 leg position targets."""
        terms = self._terms(cmd)
        if self.hist is None:
            self.hist = [[t.clone()] * HISTORY for t in terms]
        else:
            for h, t in zip(self.hist, terms):
                h.pop(0)
                h.append(t.clone())
        parts = []
        for k, h in enumerate(self.hist):
            parts += [h[-1]] if k == 2 else h  # the command has no history
        self.action = self.net(torch.cat(parts, dim=-1))  # observed as last_action next step
        return self.default + ACTION_SCALE * self.action


@configclass
class WeldSceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.9, 0.9, 0.9))
    )
    robot: ArticulationCfg = None


def target_world_pose() -> "wpc.Pose":
    """W in the world: --target_dist ahead of the spawn pose, on the table top."""
    x, y, yaw = args_cli.spawn
    d = args_cli.target_dist
    return wpc.Pose(
        (x + d * math.cos(yaw), y + d * math.sin(yaw), args_cli.table_height),
        wpc.quat_from_yaw(yaw + args_cli.target_yaw),
    )


def add_target(cfg: "WeldSceneCfg") -> None:
    """Table + workpiece parts as static colliders (no rigid body), placed once at startup."""
    W = target_world_pose()
    wp = wpc.make(args_cli.target)
    colors = {"table": (0.35, 0.35, 0.38)}
    for shape in [wpc.table_box(args_cli.table_height)] + wp.parts:
        pose = W.compose(shape.pose)
        common = dict(
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colors.get(shape.name, (0.7, 0.7, 0.72)),
                                                        metallic=0.6),
        )
        if isinstance(shape, wpc.Box):
            spawn = sim_utils.CuboidCfg(size=shape.size, **common)
        else:
            spawn = sim_utils.CylinderCfg(radius=shape.radius, height=shape.height, axis="Z", **common)
        setattr(cfg, f"target_{shape.name}", AssetBaseCfg(
            prim_path=f"/World/target/{shape.name}", spawn=spawn,
            init_state=AssetBaseCfg.InitialStateCfg(pos=pose.p, rot=pose.q),
        ))


def _shape_spawn(shape, rigid: bool):
    colors = {"table": (0.35, 0.35, 0.38)}
    common = dict(
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colors.get(shape.name, (0.7, 0.7, 0.72)),
                                                    metallic=0.6),
    )
    if rigid:  # kinematic: moved by writing its pose, immovable for the robot
        common["rigid_props"] = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)
        common["mass_props"] = sim_utils.MassPropertiesCfg(mass=10.0)
    if isinstance(shape, wpc.Box):
        return sim_utils.CuboidCfg(size=shape.size, **common)
    return sim_utils.CylinderCfg(radius=shape.radius, height=shape.height, axis="Z", **common)


def target_shapes(kind: str) -> list:
    return [wpc.table_box(args_cli.table_height)] + wpc.make(kind).parts


def parked_pose(i: int) -> "wpc.Pose":
    """Out of sight under the floor, one spot per kind."""
    return wpc.Pose((3.0 * i, 0.0, -10.0), (1.0, 0.0, 0.0, 0.0))


def add_placeable(cfg: "WeldSceneCfg") -> None:
    """Every kind's table + parts as kinematic rigid bodies, parked (/sim/place_target moves them)."""
    for i, kind in enumerate(wpc.MAKERS):
        for shape in target_shapes(kind):
            pose = parked_pose(i).compose(shape.pose)
            setattr(cfg, f"place_{kind}_{shape.name}", RigidObjectCfg(
                prim_path=f"/World/targets/{kind}_{shape.name}", spawn=_shape_spawn(shape, rigid=True),
                init_state=RigidObjectCfg.InitialStateCfg(pos=pose.p, rot=pose.q),
            ))


def shape_triangles(shape, pose: "wpc.Pose", n_seg: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """World-frame triangles of a placed Box / Cylinder (for the LiDAR's raycast mesh)."""
    if isinstance(shape, wpc.Box):
        hx, hy, hz = (v / 2 for v in shape.size)
        local = [(sx * hx, sy * hy, sz * hz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        tris = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
                (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    else:
        r, hz = shape.radius, shape.height / 2
        ring = [(r * math.cos(2 * math.pi * k / n_seg), r * math.sin(2 * math.pi * k / n_seg)) for k in range(n_seg)]
        local = [(x, y, -hz) for x, y in ring] + [(x, y, hz) for x, y in ring] + [(0, 0, -hz), (0, 0, hz)]
        tris = []
        for k in range(n_seg):
            k1 = (k + 1) % n_seg
            tris += [(k, k1, n_seg + k1), (k, n_seg + k1, n_seg + k), (2 * n_seg, k1, k), (2 * n_seg + 1, n_seg + k, n_seg + k1)]
    pts = [pose.compose(wpc.Pose(p)).p for p in local]
    return np.asarray(pts, dtype=np.float32), np.asarray(tris, dtype=np.int64)


def lidar_mount() -> tuple[tuple, tuple]:
    """base -> lidar from the welding URDF's `lidar_joint`, so the sim and TF agree."""
    import xml.etree.ElementTree as ET

    joint = next(j for j in ET.parse(WELD_URDF).getroot().iter("joint") if j.get("name") == "lidar_joint")
    origin = joint.find("origin")
    xyz = tuple(float(v) for v in origin.get("xyz").split())
    r, p, y = (float(v) for v in origin.get("rpy").split())
    q = quat_from_euler_xyz(torch.tensor(r), torch.tensor(p), torch.tensor(y))
    return xyz, tuple(q.tolist())


def mid360_cfg(mesh_path: str) -> RollingLivoxSensorCfg:
    """MID-360 as in feat/vlfm (velocity_env_cfg_mid360.py): the recorded non-repetitive pattern,
    4,000 rows per 50 Hz step (the real 200k pts/s) cast at every 2nd point, no noise, the robot
    itself transparent. Raycast against every mesh under mesh_path, merged."""
    pos, rot = lidar_mount()
    return RollingLivoxSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RollingLivoxSensorCfg.OffsetCfg(pos=pos, rot=rot),
        ray_alignment="base",
        pattern_cfg=LivoxPatternCfg(sensor_type="mid360", samples=4000, downsample=2),
        mesh_prim_paths=[mesh_path],
        combine_scene_meshes=True,
        max_distance=30.0,  # MID-360: 40 m at 10 % reflectivity; the warehouse hall is 54 m long
        min_range=0.2,
        return_pointcloud=False,
        pointcloud_in_world_frame=False,
        enable_sensor_noise=False,
        update_frequency=50.0,
    )


def scene_cfg() -> WeldSceneCfg:
    cfg = WeldSceneCfg(num_envs=1, env_spacing=0.0)
    cfg.robot = robot_cfg()
    if not args_cli.no_lidar:
        cfg.mid360 = mid360_cfg("/World/ground" if args_cli.env == "flat" else "/World/warehouse")
    if args_cli.target != "none":
        add_target(cfg)
    if args_cli.placeable:
        add_placeable(cfg)
    if args_cli.env == "flat":
        cfg.ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    else:
        usd = args_cli.warehouse_usd
        if not (os.path.isabs(usd) or "://" in usd):
            usd = f"{ISAAC_NUCLEUS_DIR}/{usd}"
        cfg.warehouse = AssetBaseCfg(prim_path="/World/warehouse", spawn=sim_utils.UsdFileCfg(usd_path=usd))
    return cfg


def _stamp(t: float) -> TimeMsg:
    return TimeMsg(sec=int(t), nanosec=int((t - int(t)) * 1e9))


class ArmBridge(Node):
    def __init__(self, joint_names: list[str]):
        super().__init__("isaac_arm_bridge")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_js = self.create_publisher(JointState, "/sim/joint_states", 10)
        self.pub_tcp = self.create_publisher(PoseStamped, "/sim/tcp_pose", 10)
        self.pub_target = self.create_publisher(PoseStamped, "/sim/target_pose", 10)
        self.pub_imu = self.create_publisher(Imu, "/sim/imu", 10)
        self.pub_odom = self.create_publisher(Odometry, "/sim/gt_odom", 10)
        self.pub_mode = self.create_publisher(String, "/sim/mode_state", latched)
        self.pub_cloud = self.create_publisher(PointCloud2, "/utlidar/cloud", qos_profile_sensor_data)
        self.pub_cloud_band = self.create_publisher(PointCloud2, "/utlidar/cloud_band", qos_profile_sensor_data)
        self.cloud = PointCloud2(height=1, is_bigendian=False, point_step=12, is_dense=True)
        self.cloud.header.frame_id = "lidar"
        self.cloud.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                             for i, n in enumerate("xyz")]
        self.torch_on = False
        self.create_subscription(Bool, "/sim/torch", lambda m: setattr(self, "torch_on", m.data), 10)
        self.js = JointState(name=list(joint_names))
        self.tcp = PoseStamped()
        self.tcp.header.frame_id = "base"
        self.arm_cmd: dict[str, float] = {}
        self.n_cmd = 0
        self.create_subscription(JointState, "/isaac_joint_commands", self._on_cmd, 10)
        self.cmd_vel = (0.0, 0.0, 0.0)
        self.cmd_vel_wall = 0.0
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.mode_req: str | None = None
        self.create_subscription(String, "/sim/mode", lambda m: setattr(self, "mode_req", m.data.strip()), 10)
        self.place_req: dict | None = None
        self.create_subscription(String, "/sim/place_target", self._on_place, 10)
        self.reset_req: str | None = None
        self.create_subscription(String, "/sim/reset", lambda m: setattr(self, "reset_req", m.data.strip()), 10)

    def _on_place(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
            kind = req["kind"]
            if kind != "none" and kind not in wpc.MAKERS:
                raise ValueError(f"unknown kind {kind!r}")
            self.place_req = req
        except (ValueError, KeyError, TypeError) as e:
            log(f"[WARN] /sim/place_target {msg.data!r} ignored: {e}")

    def _on_cmd(self, msg: JointState) -> None:
        for n, q in zip(msg.name, msg.position):
            if n in ARM_JOINTS:
                self.arm_cmd[n] = q
        if self.n_cmd == 0:
            log(f"[INFO] first /isaac_joint_commands: {dict(zip(msg.name, msg.position))}")
        self.n_cmd += 1

    def _on_cmd_vel(self, msg: Twist) -> None:
        raw = (msg.linear.x, msg.linear.y, msg.angular.z)
        self.cmd_vel = tuple(min(max(v, lo), hi) for v, (lo, hi) in zip(raw, CMD_LIMITS))
        self.cmd_vel_wall = time.time()

    def current_cmd_vel(self) -> tuple[float, float, float]:
        """Latest /cmd_vel, 0 when stale, small commands lifted past the policy's deadband."""
        if time.time() - self.cmd_vel_wall > args_cli.cmd_timeout:
            return (0.0, 0.0, 0.0)
        vx, vy, wz = self.cmd_vel
        lin = math.hypot(vx, vy)
        if 0.02 < lin < args_cli.min_walk_speed:
            vx, vy = vx * args_cli.min_walk_speed / lin, vy * args_cli.min_walk_speed / lin
        elif lin <= 0.02 and 0.02 < abs(wz) < args_cli.min_walk_wz:
            wz = math.copysign(args_cli.min_walk_wz, wz)
        return (vx, vy, wz)

    def publish_mode(self, mode: str, note: str = "") -> None:
        self.pub_mode.publish(String(data=mode))
        log(f"[INFO] mode: {mode} {note}")

    def publish_target(self, t: float, pos, quat_wxyz) -> None:
        msg = PoseStamped()
        msg.header.stamp = _stamp(t)
        msg.header.frame_id = "base"
        p, o = msg.pose.position, msg.pose.orientation
        p.x, p.y, p.z = pos.tolist()
        o.w, o.x, o.y, o.z = quat_wxyz.tolist()
        self.pub_target.publish(msg)

    def publish(self, t: float, q, dq, tcp_pos, tcp_quat_wxyz) -> None:
        stamp = _stamp(t)
        self.pub_clock.publish(Clock(clock=stamp))
        self.js.header.stamp = stamp
        self.js.position = q.tolist()
        self.js.velocity = dq.tolist()
        self.pub_js.publish(self.js)
        self.tcp.header.stamp = stamp
        p, o = self.tcp.pose.position, self.tcp.pose.orientation
        p.x, p.y, p.z = tcp_pos.tolist()
        o.w, o.x, o.y, o.z = tcp_quat_wxyz.tolist()
        self.pub_tcp.publish(self.tcp)

    def publish_cloud(self, t: float, xyz, band) -> None:
        """xyz: (N, 3) float32 in the `lidar` frame; band: mask for /utlidar/cloud_band."""
        msg = self.cloud
        msg.header.stamp = _stamp(t)
        for pub, pts in ((self.pub_cloud, xyz), (self.pub_cloud_band, xyz[band])):
            msg.width = len(pts)
            msg.row_step = msg.point_step * msg.width
            msg.data = pts.tobytes()
            pub.publish(msg)

    def publish_base(self, t: float, pos_w, quat_w, lin_vel_b, ang_vel_b, acc_b) -> None:
        """/sim/imu (trunk frame `base`) and /sim/gt_odom (world -> base, twist in base)."""
        stamp = _stamp(t)
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = stamp, "base"
        o = imu.orientation
        o.w, o.x, o.y, o.z = quat_w.tolist()
        av, la = imu.angular_velocity, imu.linear_acceleration
        av.x, av.y, av.z = ang_vel_b.tolist()
        la.x, la.y, la.z = acc_b.tolist()
        self.pub_imu.publish(imu)
        od = Odometry()
        od.header.stamp, od.header.frame_id, od.child_frame_id = stamp, "world", "base"
        p, o = od.pose.pose.position, od.pose.pose.orientation
        p.x, p.y, p.z = pos_w.tolist()
        o.w, o.x, o.y, o.z = quat_w.tolist()
        lv, av = od.twist.twist.linear, od.twist.twist.angular
        lv.x, lv.y, lv.z = lin_vel_b.tolist()
        av.x, av.y, av.z = ang_vel_b.tolist()
        self.pub_odom.publish(od)


class Modes:
    """walk / settling (/ sitting) / work (/ rising) / fallen (doc/design/arm_moveit.md §6).
    --f0 is always work."""

    def __init__(self, robot, policy: LegPolicy | None, bridge: ArmBridge, arm_ids: list[int]):
        self.robot, self.policy, self.bridge, self.arm_ids = robot, policy, bridge, arm_ids
        self.base_id = robot.find_bodies("base")[0][0]
        self.mode = "work" if policy is None else "walk"
        self.pin_pose: torch.Tensor | None = None  # root pose (pos, quat wxyz) the trunk is held at
        self.leg_hold: torch.Tensor | None = None
        self.still_t = 0.0
        self.settle_t = 0.0
        self.max_drift = self.max_tilt = 0.0  # largest trunk offset from the clamp pose (m, rad), §14-5
        self.blend: tuple[torch.Tensor, torch.Tensor] | None = None  # leg targets from -> to (crouch)
        self.blend_t = 0.0
        self.stand_hold: torch.Tensor | None = None  # the policy's standing leg targets, to rise to
        if policy is not None:
            names = robot.joint_names
            self.crouch = torch.tensor([[0.0 if names[i].endswith("_hip_joint") else
                                         CROUCH_THIGH if names[i].endswith("_thigh_joint") else CROUCH_CALF
                                         for i in policy.leg_ids]], device=robot.device)

    def set(self, mode: str, note: str = "") -> None:
        self.mode = mode
        d = self.robot.data
        self.bridge.publish_mode(mode, f"{note}(trunk {[round(v, 3) for v in d.root_pos_w[0].tolist()]},"
                                       f" gravity_b {[round(v, 2) for v in d.projected_gravity_b[0].tolist()]})")

    def request(self, req: str) -> None:
        if self.policy is None:
            log(f"[WARN] /sim/mode {req!r} ignored: --f0 has no policy")
        elif req == "work" and self.mode == "walk":
            self.still_t = self.settle_t = 0.0
            self.set("settling")
        elif req == "walk" and self.mode in ("work", "settling", "sitting"):
            arm = self.robot.data.joint_pos[0, self.arm_ids].tolist()
            off = max(abs(a - b) for a, b in zip(arm, FOLDED))
            if self.mode in ("work", "sitting") and off > 0.1:
                log(f"[WARN] /sim/mode walk refused: arm {off:.2f} rad from folded (fold it first, §6)")
                return
            if self.mode != "settling" and args_cli.work_pose == "crouch":
                # to the policy's own standing targets: from its default pose (sagging to 0.27 m)
                # the restarted policy fell
                self.pin_pose = None
                self.unpin()
                self.start_blend(self.stand_hold)
                self.set("rising")
                return
            self.pin_pose = self.leg_hold = None
            self.unpin()
            self.policy.restart()
            self.set("walk")
        elif req not in ("walk", "work"):
            log(f"[WARN] unknown /sim/mode {req!r}")

    def policy_step(self, dt: float) -> torch.Tensor | None:
        """At 50 Hz: leg targets while the policy runs (walk, settling), else None."""
        d = self.robot.data
        if self.mode != "fallen" and d.projected_gravity_b[0, 2] > -0.5:
            self.set("fallen")  # tilted beyond 60 deg; the demo resets the sim (§13)
        if self.mode in ("sitting", "rising"):
            self.step_blend(dt)
            return None
        if self.mode not in ("walk", "settling"):
            return None
        if self.mode == "walk":
            cmd = self.bridge.current_cmd_vel()
        else:  # settling: stand still until the trunk is quiet, then pin it where it is
            cmd = (0.0, 0.0, 0.0)
            quiet = (d.root_lin_vel_b[0].norm() < SETTLE_LIN) and (d.root_ang_vel_b[0].norm() < SETTLE_ANG)
            self.still_t = self.still_t + dt if quiet else 0.0
            self.settle_t += dt
            if self.still_t >= SETTLE_HOLD or self.settle_t >= SETTLE_MAX:
                if self.still_t < SETTLE_HOLD:
                    log("[WARN] trunk did not settle within %.1f s; pinning anyway" % SETTLE_MAX)
                # the policy's last targets, not the joint positions: those sit below the targets
                # by the load, and holding them would leave the legs limp
                self.leg_hold = (self.policy.default + ACTION_SCALE * self.policy.action).clone()
                if args_cli.work_pose == "crouch":
                    # blend from the joint positions: the stiffer gains at the policy's targets
                    # jerked the trunk up 3 cm
                    self.stand_hold = self.leg_hold
                    self.leg_hold = d.joint_pos[:, self.policy.leg_ids].clone()
                    self.leg_gains(True)
                    self.start_blend(self.crouch)
                    self.set("sitting")
                    return None
                self.clamp_here()
                self.set("work")
                return None
        return self.policy.step(torch.tensor([cmd], device=d.joint_pos.device))

    def clamp_here(self) -> None:
        """Start the F1 clamp at the trunk's current pose."""
        d = self.robot.data
        self.pin_pose = torch.cat([d.root_pos_w, d.root_quat_w], dim=-1).clone()
        self.max_drift = self.max_tilt = 0.0
        self.int_lin = torch.zeros(1, 3, device=d.joint_pos.device)
        self.int_rot = torch.zeros(1, 3, device=d.joint_pos.device)

    def leg_gains(self, stiff: bool) -> None:
        for name in ("legs_hip_thigh", "legs_calf"):
            act = self.robot.actuators[name]
            act.stiffness[:] = CROUCH_KP if stiff else act.cfg.stiffness
            act.damping[:] = CROUCH_KD if stiff else act.cfg.damping

    def start_blend(self, to: torch.Tensor) -> None:
        """Held leg targets from leg_hold to `to` over CROUCH_TIME (smoothstep)."""
        self.blend, self.blend_t, self.still_t = (self.leg_hold.clone(), to.clone()), 0.0, 0.0

    def step_blend(self, dt: float) -> None:
        """sitting / rising at 50 Hz; once there and the trunk is quiet: sitting -> work, rising -> walk."""
        d = self.robot.data
        self.blend_t += dt
        a = min(1.0, self.blend_t / CROUCH_TIME)
        a = a * a * (3.0 - 2.0 * a)
        self.leg_hold = self.blend[0] + a * (self.blend[1] - self.blend[0])
        if self.blend_t < CROUCH_TIME:
            return
        quiet = (d.root_lin_vel_b[0].norm() < SETTLE_LIN) and (d.root_ang_vel_b[0].norm() < SETTLE_ANG)
        self.still_t = self.still_t + dt if quiet else 0.0
        if self.still_t < SETTLE_HOLD and self.blend_t < CROUCH_TIME + SETTLE_MAX:
            return
        if self.still_t < SETTLE_HOLD:
            log(f"[WARN] trunk not quiet {SETTLE_MAX:.1f} s after {self.mode}; going on")
        self.blend = None
        if self.mode == "sitting":
            # clamped too: on the folded legs alone the trunk pitched 30 mrad as the arm reached out
            # (9 mm at the TCP)
            self.clamp_here()
            self.set("work", "(crouched) ")
        else:
            self.pin_pose = self.leg_hold = None
            self.leg_gains(False)
            self.policy.restart()
            self.set("walk", "(stood up) ")

    def pin(self) -> None:
        """Every physics step in work (F1): a stiff spring-damper wrench on the trunk toward the
        pinned pose, like a clamp. (Writing the root pose back every step instead leaves the arm
        joints tens of mrad off their targets: the teleport fights the joint drives.)"""
        if self.mode != "work" or self.pin_pose is None:
            return
        d = self.robot.data
        dp = self.pin_pose[:, :3] - d.root_pos_w
        rot = axis_angle_from_quat(quat_mul(self.pin_pose[:, 3:], quat_conjugate(d.root_quat_w)))
        self.max_drift = max(self.max_drift, dp.norm().item())
        self.max_tilt = max(self.max_tilt, rot.norm().item())
        if self.max_drift > PIN_GIVE_UP[0] or self.max_tilt > PIN_GIVE_UP[1]:
            log(f"[WARN] F1 clamp released: trunk {dp[0].tolist()} m, {rot[0].tolist()} rad off the clamp pose,"
                f" lin vel {d.root_lin_vel_w[0].tolist()}, ang vel {d.root_ang_vel_w[0].tolist()}")
            self.pin_pose = None
            self.unpin()
            return
        self.int_lin += dp * PHYSICS_DT
        self.int_rot += rot * PHYSICS_DT
        force = PIN_K_LIN * dp - PIN_D_LIN * d.root_lin_vel_w + PIN_I_LIN * self.int_lin
        torque = PIN_K_ROT * rot - PIN_D_ROT * d.root_ang_vel_w + PIN_I_ROT * self.int_rot
        # In the trunk frame: with is_global=True Isaac Lab's wrench composer converts with a trunk pose
        # it caches once and never refreshes, so every clamp after the first one pushed in the first
        # clamp's directions (it flipped the robot at the 2nd target of M4 run 1/2).
        q = d.body_quat_w[:, self.base_id]
        force_b, torque_b = quat_apply_inverse(q, force), quat_apply_inverse(q, torque)
        self.robot.set_external_force_and_torque(force_b[:, None], torque_b[:, None], body_ids=[self.base_id])

    def unpin(self) -> None:
        z = torch.zeros(1, 1, 3, device=self.robot.device)
        self.robot.set_external_force_and_torque(z, z, body_ids=[self.base_id])

    def stand_up(self) -> torch.Tensor:
        """/sim/reset stand: the trunk upright at the spawn height where it is (same x, y, yaw), at
        rest, legs at the default pose (the arm stays as it is), then walk. Returns the leg targets."""
        d = self.robot.data
        root = d.default_root_state.clone()
        yaw = euler_xyz_from_quat(d.root_quat_w)[2]
        zero = torch.zeros_like(yaw)
        root[:, :2] = d.root_pos_w[:, :2]
        root[:, 3:7] = quat_from_euler_xyz(zero, zero, yaw)
        root[:, 7:] = 0.0
        self.robot.write_root_pose_to_sim(root[:, :7])
        self.robot.write_root_velocity_to_sim(root[:, 7:])
        legs = self.policy.leg_ids
        jp = d.joint_pos.clone()
        jp[:, legs] = d.default_joint_pos[:, legs]
        self.robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
        self.pin_pose = self.leg_hold = self.blend = None
        self.leg_gains(False)
        self.unpin()
        self.policy.restart()
        self.set("walk", "(reset: stood up in place) ")
        return jp[:, legs]


def main():
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=PHYSICS_DT, render_interval=RENDER_EVERY, device=args_cli.device)
    )
    sim.set_camera_view(eye=(1.8, -1.8, 1.4), target=(0.4, 0.0, 0.5))
    t0 = time.time()
    scene = InteractiveScene(scene_cfg())
    sim.reset()
    scene.update(PHYSICS_DT)  # fill the data buffers before the first policy observation
    log(f"[INFO] scene ({args_cli.env}) loaded in {time.time() - t0:.1f} s")
    if args_cli.env == "warehouse":
        # Does the environment come with colliders (doc/design/arm_moveit.md §4)?
        import omni.usd
        from pxr import Usd, UsdGeom, UsdPhysics

        root = omni.usd.get_context().get_stage().GetPrimAtPath("/World/warehouse")
        prims = list(Usd.PrimRange(root))
        meshes = [p for p in prims if p.IsA(UsdGeom.Mesh)]
        colliders = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(root).ComputeAlignedRange()
        log(f"[INFO] warehouse: {len(meshes)} meshes, {len(colliders)} with CollisionAPI,"
            f" bounds min {tuple(round(v, 2) for v in bbox.GetMin())} max {tuple(round(v, 2) for v in bbox.GetMax())}")

    robot = scene["robot"]
    device = sim.device
    names = robot.data.joint_names
    arm_ids = [names.index(n) for n in ARM_JOINTS]
    # Generalized gravity forces carry 6 root DOFs in front for a floating base.
    gravity_ids = [i + (0 if robot.is_fixed_base else 6) for i in arm_ids]
    base_id = robot.find_bodies("base")[0][0]
    link6_id = robot.find_bodies("link06")[0][0]
    tcp_off = torch.tensor([TCP_OFFSET], device=device)
    tcp_rot = quat_from_euler_xyz(*(torch.tensor([a], device=device) for a in TCP_RPY))

    W = target_world_pose()
    target_pos_w = torch.tensor([W.p], device=device)
    target_quat_w = torch.tensor([W.q], device=device)
    target_active = args_cli.target != "none"
    placeable = {kind: [(scene[f"place_{kind}_{sh.name}"], sh) for sh in target_shapes(kind)]
                 for kind in wpc.MAKERS} if args_cli.placeable else {}
    try:
        from isaacsim.core.utils.extensions import enable_extension as _enable

        _enable("isaacsim.util.debug_draw")
        from isaacsim.util.debug_draw import _debug_draw

        draw = _debug_draw.acquire_debug_draw_interface()
    except Exception as e:  # cosmetic only
        log(f"[WARN] no debug draw, no bead in Isaac: {e}")
        draw = None
    last_tcp_w = None

    rclpy.init()
    bridge = ArmBridge(names)
    log(f"[INFO] ROS 2 bridge up (domain {os.environ.get('ROS_DOMAIN_ID', '0')}): "
        "/clock /sim/joint_states /sim/tcp_pose /sim/imu /sim/gt_odom <- /isaac_joint_commands /cmd_vel /sim/mode")

    policy = None
    if not args_cli.f0:
        path = args_cli.policy if os.path.isabs(args_cli.policy) else os.path.join(REPO_ROOT, args_cli.policy)
        policy = LegPolicy(robot, path, device)
        log(f"[INFO] leg policy {path}; joints {names}")
    modes = Modes(robot, policy, bridge, arm_ids)
    bridge.publish_mode(modes.mode)
    if policy is not None and args_cli.mode == "work":
        modes.request("work")

    target = robot.data.default_joint_pos.clone()
    pub_every = max(1, round(1.0 / (args_cli.state_hz * PHYSICS_DT)))
    sim_t, step = 0.0, 0
    prev_lin_vel_w = robot.data.root_lin_vel_w.clone()
    scanner = None if args_cli.no_lidar else scene.sensors["mid360"]
    if scanner is not None:
        mount_quat = torch.tensor([scanner.cfg.offset.rot], device=device)
        max_range = float(scanner.cfg.max_distance)
        log(f"[INFO] MID-360 at {scanner.cfg.offset.pos} -> /utlidar/cloud{{,_band}} (frame lidar),"
            f" band world z {tuple(args_cli.cloud_z_band)}")
    cloud_buf: list[torch.Tensor] = []
    drift_report = None
    while simulation_app.is_running():
        loop_start = time.time()
        rclpy.spin_once(bridge, timeout_sec=0.0)
        if bridge.mode_req is not None:
            modes.request(bridge.mode_req)
            bridge.mode_req = None
        if bridge.reset_req is not None:
            if bridge.reset_req == "stand" and policy is not None:
                target[:, policy.leg_ids] = modes.stand_up()
            else:
                log(f"[WARN] /sim/reset {bridge.reset_req!r} ignored (only 'stand', not with --f0)")
            bridge.reset_req = None
        if bridge.place_req is not None:
            req, bridge.place_req = bridge.place_req, None
            if not placeable:
                log("[WARN] /sim/place_target ignored: start with --placeable")
            else:
                W = wpc.Pose((float(req.get("x", 0.0)), float(req.get("y", 0.0)), args_cli.table_height),
                             wpc.quat_from_yaw(float(req.get("yaw", 0.0))))
                tri_pts, tri_idx, n = [], [], 0
                for i, (kind, objs) in enumerate(placeable.items()):
                    here = kind == req["kind"]
                    for obj, sh in objs:
                        pose = (W if here else parked_pose(i)).compose(sh.pose)
                        obj.write_root_pose_to_sim(torch.tensor([list(pose.p) + list(pose.q)], device=device))
                        if here:
                            pts, tris = shape_triangles(sh, pose)
                            tri_pts.append(pts)
                            tri_idx.append(tris + n)
                            n += len(pts)
                target_active = req["kind"] != "none"
                target_pos_w = torch.tensor([W.p], device=device)
                target_quat_w = torch.tensor([W.q], device=device)
                if scanner is not None:
                    t_mesh = time.time()
                    scanner.set_extra_geometry(np.concatenate(tri_pts) if tri_pts else np.zeros((0, 3), np.float32),
                                               np.concatenate(tri_idx) if tri_idx else np.zeros((0, 3), np.int64))
                    log(f"[INFO] LiDAR mesh rebuilt in {time.time() - t_mesh:.1f} s")
                log(f"[INFO] target {req['kind']} at world ({W.p[0]:.2f}, {W.p[1]:.2f}), yaw {req.get('yaw', 0.0):.3f}")
        for n, q in bridge.arm_cmd.items():
            target[0, names.index(n)] = q
        if policy is not None and step % DECIMATION == 0:
            legs = modes.policy_step(DECIMATION * PHYSICS_DT)
            if legs is not None:
                target[:, policy.leg_ids] = legs
            elif modes.leg_hold is not None:
                target[:, policy.leg_ids] = modes.leg_hold
        modes.pin()
        robot.set_joint_position_target(target)
        if not args_cli.no_gravity_comp:
            g = robot.root_physx_view.get_gravity_compensation_forces()[:, gravity_ids]
            robot.set_joint_effort_target(g, joint_ids=arm_ids)
        scene.write_data_to_sim()
        # Like Isaac Lab's envs: physics-only steps, rendering separately. step(render=True) runs
        # app.update(), which advances physics by a whole render interval on top.
        sim.step(render=False)
        step += 1
        if step % RENDER_EVERY == 0:
            sim.render()
        scene.update(PHYSICS_DT)
        sim_t += PHYSICS_DT

        if step % pub_every == 0:
            d = robot.data
            # TCP in `base`: link06 pose * fixed offset, then expressed in the base body frame.
            tcp_pos_w, tcp_quat_w = combine_frame_transforms(
                d.body_pos_w[:, link6_id], d.body_quat_w[:, link6_id], tcp_off, tcp_rot
            )
            tcp_pos_b, tcp_quat_b = subtract_frame_transforms(
                d.body_pos_w[:, base_id], d.body_quat_w[:, base_id], tcp_pos_w, tcp_quat_w
            )
            bridge.publish(sim_t, d.joint_pos[0].cpu(), d.joint_vel[0].cpu(), tcp_pos_b[0].cpu(), tcp_quat_b[0].cpu())
            if target_active:
                w_pos_b, w_quat_b = subtract_frame_transforms(
                    d.body_pos_w[:, base_id], d.body_quat_w[:, base_id], target_pos_w, target_quat_w
                )
                bridge.publish_target(sim_t, w_pos_b[0].cpu(), w_quat_b[0].cpu())
            # IMU: specific force = acceleration - gravity, in the trunk frame.
            dt_pub = pub_every * PHYSICS_DT
            acc_w = (d.root_lin_vel_w - prev_lin_vel_w) / dt_pub
            acc_w[:, 2] += 9.81
            prev_lin_vel_w = d.root_lin_vel_w.clone()
            acc_b = quat_apply_inverse(d.root_quat_w, acc_w)
            bridge.publish_base(sim_t, d.root_pos_w[0].cpu(), d.root_quat_w[0].cpu(), d.root_lin_vel_b[0].cpu(),
                                d.root_ang_vel_b[0].cpu(), acc_b[0].cpu())
            # Bead: the GT TCP path while the torch is on.
            p = tuple(tcp_pos_w[0].tolist())
            if draw is not None and bridge.torch_on and last_tcp_w is not None:
                draw.draw_lines([last_tcp_w], [p], [(1.0, 0.45, 0.05, 1.0)], [6.0])
            last_tcp_w = p if bridge.torch_on else None

        # MID-360 (as feat/vlfm play_ros2.py): collect each 50 Hz scan's world-frame returns and
        # publish one full elevation sweep (cloud_accum_steps) in the lidar frame at the sweep's
        # end, i.e. deskewed into the end-of-sweep pose. No per-point time: RKO-LIO deskew off.
        if scanner is not None and step % DECIMATION == 0:
            hits_w = scanner.data.ray_hits_w[0]
            sensor_pos = scanner._get_true_sensor_pos()[0]
            dist = (hits_w - sensor_pos).norm(dim=-1)
            keep = torch.isfinite(hits_w).all(dim=-1) & (dist >= scanner.cfg.min_range) & (dist < max_range - 1e-3)
            cloud_buf.append(hits_w[keep])
            if len(cloud_buf) >= args_cli.cloud_accum_steps:
                hits = torch.cat(cloud_buf)
                cloud_buf.clear()
                rel = hits - sensor_pos
                p_base = quat_apply_inverse(scanner.data.quat_w[0].expand(len(rel), 4), rel)
                p_lidar = quat_apply_inverse(mount_quat.expand(len(rel), 4), p_base)
                lo, hi = args_cli.cloud_z_band
                band = ((hits[:, 2] >= lo) & (hits[:, 2] <= hi)).cpu().numpy()
                bridge.publish_cloud(sim_t, p_lidar.cpu().numpy().astype("float32"), band)
        if modes.mode == "work" and modes.pin_pose is not None and step % 1000 == 0:
            m = (modes.max_drift, modes.max_tilt)
            if m != drift_report:
                drift_report = m
                log(f"[INFO] F1: max trunk offset from the clamp pose {m[0] * 1000:.3f} mm, {m[1] * 1000:.3f} mrad")
        if modes.mode != "work":
            drift_report = None

        if not args_cli.no_realtime:
            sleep = PHYSICS_DT - (time.time() - loop_start)
            if sleep > 0:
                time.sleep(sleep)

    bridge.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
    simulation_app.close()
