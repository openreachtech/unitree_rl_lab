"""Isaac side of the Aliengo+Z1 welding demo: the arm under MoveIt 2, base fixed (M1).

doc/design/arm_moveit.md §3, §6 (F0), §8. No policy yet: the trunk is fixed to the world
(fix_root_link, mode F0), the legs PD-hold the standing pose and the Z1 follows the joint
targets ros2_control sends. Pair with

    ros2 launch aliengo_z1_moveit_config arm.launch.py hardware:=isaac     # system ROS shell

Publishes (Isaac's bundled rclpy, py3.11 -- standard messages only):
  /clock               rosgraph_msgs/Clock          sim time; the ROS side runs use_sim_time
  /sim/joint_states    sensor_msgs/JointState       legs 12 + arm 6, position + velocity
  /sim/tcp_pose        geometry_msgs/PoseStamped    torch TCP in `base` (GT; evaluation only)
  /sim/target_pose     geometry_msgs/PoseStamped    workpiece frame W in `base` (GT; stands in for
                                                    the close-range perception, §5.2) -- with --target
Subscribes:
  /isaac_joint_commands  sensor_msgs/JointState     arm position targets (TopicBasedSystem)
  /sim/torch             std_msgs/Bool              torch on: the TCP path is drawn as the bead

--target spawns a table and a workpiece (ros2/weld_demo/weld_demo/workpieces.py, the same
definition the ROS side plans with) --target_dist in front of the robot.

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
parser.add_argument("--table_height", type=float, default=0.40, help="Table top above the ground (m).")
parser.add_argument(
    "--target_dist", type=float, default=0.50, help="Workpiece origin W ahead of `base` along its heading (m)."
)
parser.add_argument("--target_yaw", type=float, default=0.0, help="Workpiece yaw relative to the robot (rad).")
parser.add_argument("--no_gravity_comp", action="store_true", help="Arm PD only (to see the sag).")
parser.add_argument("--state_hz", type=float, default=200.0, help="/sim/joint_states rate (<= physics rate).")
parser.add_argument("--no_realtime", action="store_true", help="Do not pace the loop to wall time.")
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
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import combine_frame_transforms, quat_from_euler_xyz, subtract_frame_transforms

from unitree_rl_lab.assets.robots.unitree import UNITREE_ALIENGO_Z1_CFG

ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
# link06 -> tcp, as in build_aliengo_z1_ros_description.py: flange 0.051 + torch 0.20 + stick-out
# 0.015 along link06 +x, then rotated so tcp z is the torch axis. The importer merges the fixed
# torch/tcp links into link06, so the TCP is recomputed here.
TCP_OFFSET = (0.051 + 0.20 + 0.015, 0.0, 0.0)
TCP_RPY = (0.0, math.pi / 2, 0.0)
PHYSICS_DT = 0.005
RENDER_EVERY = 4


def log(msg: str) -> None:
    """Kit replaces sys.stdout once the app is up and plain print() never reaches the console."""
    sys.__stdout__.write(msg + "\n")
    sys.__stdout__.flush()


def robot_cfg() -> ArticulationCfg:
    """UNITREE_ALIENGO_Z1_CFG with the torch instead of the gripper, trunk fixed (F0)."""
    base = UNITREE_ALIENGO_Z1_CFG
    if not os.path.isfile(WELD_URDF):
        raise FileNotFoundError(f"{WELD_URDF} missing: run scripts/tools/build_aliengo_z1_ros_description.py")
    spawn = base.spawn.replace(asset_path=WELD_URDF, fix_base=True)
    joint_pos = {k: v for k, v in base.init_state.joint_pos.items() if k != "jointGripper"}
    actuators = {k: v for k, v in base.actuators.items() if k != "gripper"}
    x, y, yaw = args_cli.spawn
    q = quat_from_euler_xyz(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(yaw))
    init = base.init_state.replace(pos=(x, y, base.init_state.pos[2]), rot=tuple(q.tolist()), joint_pos=joint_pos)
    return base.replace(prim_path="{ENV_REGEX_NS}/Robot", spawn=spawn, init_state=init, actuators=actuators)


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


def scene_cfg() -> WeldSceneCfg:
    cfg = WeldSceneCfg(num_envs=1, env_spacing=0.0)
    cfg.robot = robot_cfg()
    if args_cli.target != "none":
        add_target(cfg)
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
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_js = self.create_publisher(JointState, "/sim/joint_states", 10)
        self.pub_tcp = self.create_publisher(PoseStamped, "/sim/tcp_pose", 10)
        self.pub_target = self.create_publisher(PoseStamped, "/sim/target_pose", 10)
        self.torch_on = False
        self.create_subscription(Bool, "/sim/torch", lambda m: setattr(self, "torch_on", m.data), 10)
        self.js = JointState(name=list(joint_names))
        self.tcp = PoseStamped()
        self.tcp.header.frame_id = "base"
        self.arm_cmd: dict[str, float] = {}
        self.n_cmd = 0
        self.create_subscription(JointState, "/isaac_joint_commands", self._on_cmd, 10)

    def _on_cmd(self, msg: JointState) -> None:
        for n, q in zip(msg.name, msg.position):
            if n in ARM_JOINTS:
                self.arm_cmd[n] = q
        if self.n_cmd == 0:
            log(f"[INFO] first /isaac_joint_commands: {dict(zip(msg.name, msg.position))}")
        self.n_cmd += 1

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


def main():
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=PHYSICS_DT, render_interval=RENDER_EVERY, device=args_cli.device)
    )
    sim.set_camera_view(eye=(1.8, -1.8, 1.4), target=(0.4, 0.0, 0.5))
    t0 = time.time()
    scene = InteractiveScene(scene_cfg())
    sim.reset()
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
    # Generalized gravity forces carry 6 root DOFs in front for a floating base (F1, M3).
    gravity_ids = [i + (0 if robot.is_fixed_base else 6) for i in arm_ids]
    base_id = robot.find_bodies("base")[0][0]
    link6_id = robot.find_bodies("link06")[0][0]
    tcp_off = torch.tensor([TCP_OFFSET], device=device)
    tcp_rot = quat_from_euler_xyz(*(torch.tensor([a], device=device) for a in TCP_RPY))

    W = target_world_pose()
    target_pos_w = torch.tensor([W.p], device=device)
    target_quat_w = torch.tensor([W.q], device=device)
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
        "/clock /sim/joint_states /sim/tcp_pose <- /isaac_joint_commands")

    target = robot.data.default_joint_pos.clone()
    pub_every = max(1, round(1.0 / (args_cli.state_hz * PHYSICS_DT)))
    sim_t, step = 0.0, 0
    while simulation_app.is_running():
        loop_start = time.time()
        rclpy.spin_once(bridge, timeout_sec=0.0)
        for n, q in bridge.arm_cmd.items():
            target[0, names.index(n)] = q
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
            if args_cli.target != "none":
                w_pos_b, w_quat_b = subtract_frame_transforms(
                    d.body_pos_w[:, base_id], d.body_quat_w[:, base_id], target_pos_w, target_quat_w
                )
                bridge.publish_target(sim_t, w_pos_b[0].cpu(), w_quat_b[0].cpu())
            # Bead: the GT TCP path while the torch is on.
            p = tuple(tcp_pos_w[0].tolist())
            if draw is not None and bridge.torch_on and last_tcp_w is not None:
                draw.draw_lines([last_tcp_w], [p], [(1.0, 0.45, 0.05, 1.0)], [6.0])
            last_tcp_w = p if bridge.torch_on else None

        if not args_cli.no_realtime:
            sleep = PHYSICS_DT - (time.time() - loop_start)
            if sleep > 0:
                time.sleep(sleep)

    bridge.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
    simulation_app.close()
