"""The welding demo's state machine (doc/design/arm_moveit.md M4, §5.2, §7, §13).

    ros2 run weld_demo demo --ros-args -p seed:=1

Needs Isaac with --placeable and aliengo_z1_nav_bringup aliengo_z1_demo.launch.py (localization in
the saved map, Nav2, MoveIt). For each of `targets` workpieces (kinds cycled, shuffled):

  PICK      a random spot in the map: free around the table, the stand and the stage poses, inside
            the mapped walls, `r_min`..`r_max` from the robot, and Nav2 can plan to the stage pose
  PLACE     /sim/place_target (world frame: map -> world from the start pose, see below)
  NAV       Nav2 NavigateToPose to the stage pose, `stage` m behind the stand pose (the goal
            checker is position-only, 0.15 m)
  FACE      turn in place until W's yaw in `base` is small (/sim/target_pose)
  APPROACH  `weld_demo approach` (walk in, settle, pin: §7.1)
  WELD      `weld_demo weld_once` (its RESULT line is the score)
  LEAVE     /sim/mode walk, back up `leave` m so Nav2 starts clear of the table

A fall (/sim/mode_state fallen) at any point: stop what runs, /sim/reset stand, fold the arm, and
redo the target from NAV (up to `retries` times). The robot stands up where it fell (§13).

Map -> world: the map's origin is the pose the robot started the mapping runs from, which is the
spawn pose after the robot has settled (about 7 deg off the commanded yaw, §7). At startup the
robot stands at that spawn again: world <- map = GT(world <- base) * TF(map <- base)^-1.
"""

from __future__ import annotations

import json
import math
import os
import random
import signal
import subprocess
import threading
import time

import numpy as np
import rclpy
import tf2_ros
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String

from . import workpieces as wpc
from .approach import WINDOWS
from .moveit_client import FOLDED, MoveItClient, error_name

KINDS = list(wpc.MAKERS)


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def compose(a, b):
    """Planar poses (x, y, yaw): a * b."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], math.remainder(a[2] + b[2], 2 * math.pi))


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


class Fell(Exception):
    pass


class Demo(Node):
    def __init__(self):
        super().__init__("weld_demo")
        p = self.declare_parameter
        p("targets", 3)
        p("seed", -1)  # < 0: from the clock
        p("r_min", 3.0)  # m from the robot to the workpiece
        p("r_max", 12.0)
        p("stage", 0.8)  # m behind the stand pose
        p("leave", 0.7)  # m to back up after welding
        p("retries", 2)  # per target, after falls / failed approaches
        p("table_clear", 0.65)  # m free around the table center (table 0.40 x 0.60 + margin)
        p("pose_clear", 0.55)  # m free around the stand and stage poses (footprint 0.80 x 0.44)
        self.g = lambda n: self.get_parameter(n).value
        seed = self.g("seed")
        self.rng = random.Random(None if seed < 0 else seed)
        self.mc = MoveItClient(self)
        self.map: OccupancyGrid | None = None
        self.gt: Odometry | None = None
        self.target: PoseStamped | None = None
        self.mode: str | None = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, "/map", lambda m: setattr(self, "map", m), map_qos)
        self.create_subscription(Odometry, "/sim/gt_odom", lambda m: setattr(self, "gt", m), 10)
        self.create_subscription(PoseStamped, "/sim/target_pose", lambda m: setattr(self, "target", m), 10)
        self.create_subscription(String, "/sim/mode_state", self._on_mode, latched)
        self.pub_place = self.create_publisher(String, "/sim/place_target", 10)
        self.pub_reset = self.create_publisher(String, "/sim/reset", 10)
        self.pub_mode = self.create_publisher(String, "/sim/mode", 10)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_initialpose = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.plan = ActionClient(self, ComputePathToPose, "compute_path_to_pose")
        self.tf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tf, self)
        self.fell = False
        self.world_map = None  # (x, y, yaw): world <- map

    # ---- plumbing ----------------------------------------------------------------------------
    def _on_mode(self, m: String) -> None:
        if m.data == "fallen" and self.mode != "fallen":
            self.fell = True
        self.mode = m.data

    def log(self, msg: str) -> None:
        self.get_logger().info(msg)

    def now(self) -> float:
        st = self.gt.header.stamp
        return st.sec + st.nanosec * 1e-9

    def spin(self, sec: float, check_fall: bool = True) -> None:
        """Spin for `sec` of sim time."""
        end = self.now() + sec
        while self.now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if check_fall and self.fell:
                raise Fell()

    def wait_for(self, cond, what: str, timeout: float = 60.0) -> None:
        t_end = time.time() + timeout
        while not cond():
            if time.time() > t_end:
                raise RuntimeError(f"timed out waiting for {what}")
            rclpy.spin_once(self, timeout_sec=0.1)

    def await_future(self, fut, timeout: float, check_fall: bool = True):
        t_end = time.time() + timeout
        while not fut.done():
            rclpy.spin_once(self, timeout_sec=0.05)
            if check_fall and self.fell:
                raise Fell()
            if time.time() > t_end:
                return None
        return fut.result()

    def send(self, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> None:
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
        self.pub_cmd.publish(t)

    def map_pose(self):
        t = self.tf.lookup_transform("map", "base", Time()).transform
        return (t.translation.x, t.translation.y, _yaw(t.rotation))

    def gt_pose(self):
        p, q = self.gt.pose.pose.position, self.gt.pose.pose.orientation
        return (p.x, p.y, _yaw(q))

    # ---- picking a spot ----------------------------------------------------------------------
    def clearance(self):
        """Distance (m) of every cell to the nearest non-free cell, and the map's bounds."""
        from scipy.ndimage import distance_transform_edt

        m = self.map
        a = np.asarray(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        free = (a >= 0) & (a < 20)
        dist = distance_transform_edt(free) * m.info.resolution
        occ = np.argwhere(a >= 65)
        lo, hi = occ.min(axis=0), occ.max(axis=0)  # rows, cols of the walls' bounding box
        return dist, lo, hi

    def cell(self, x: float, y: float):
        info = self.map.info
        o = info.origin.position
        return int((y - o.y) / info.resolution), int((x - o.x) / info.resolution)

    def poses_for(self, w):
        """W (x, y, yaw) in map -> stand pose, stage pose, table center, all (x, y, yaw)."""
        d = WINDOWS[self.kind][0]
        stand = compose(w, (-d, 0.0, 0.0))
        stage = compose(w, (-d - self.g("stage"), 0.0, 0.0))
        table = compose(w, (wpc.TABLE_SIZE[0] / 2 - wpc.TABLE_NEAR_EDGE, 0.0, 0.0))
        return stand, stage, table

    def free_at(self, dist, lo, hi, pose, need: float) -> bool:
        r, c = self.cell(pose[0], pose[1])
        margin = int(1.0 / self.map.info.resolution)
        if not (lo[0] + margin <= r <= hi[0] - margin and lo[1] + margin <= c <= hi[1] - margin):
            return False
        return dist[r, c] >= need

    def path_ok(self, pose) -> bool:
        goal = ComputePathToPose.Goal()
        goal.goal = self.pose_msg(pose)
        goal.use_start = False
        fut = self.plan.send_goal_async(goal)
        gh = self.await_future(fut, 10.0)
        if gh is None or not gh.accepted:
            return False
        res = self.await_future(gh.get_result_async(), 10.0)
        return res is not None and res.status == GoalStatus.STATUS_SUCCEEDED and len(res.result.path.poses) > 0

    def pick(self):
        dist, lo, hi = self.clearance()
        info = self.map.info
        here = self.map_pose()
        free_cells = np.argwhere(dist >= self.g("table_clear"))
        for attempt in range(400):
            r, c = free_cells[self.rng.randrange(len(free_cells))]
            x = info.origin.position.x + (c + 0.5) * info.resolution
            y = info.origin.position.y + (r + 0.5) * info.resolution
            if not self.g("r_min") <= math.hypot(x - here[0], y - here[1]) <= self.g("r_max"):
                continue
            w = (x, y, self.rng.uniform(-math.pi, math.pi))
            stand, stage, table = self.poses_for(w)
            if not (self.free_at(dist, lo, hi, table, self.g("table_clear"))
                    and self.free_at(dist, lo, hi, stand, self.g("pose_clear"))
                    and self.free_at(dist, lo, hi, stage, self.g("pose_clear"))):
                continue
            if not self.path_ok(stage):
                continue
            self.log(f"picked W at map ({w[0]:.2f}, {w[1]:.2f}, {math.degrees(w[2]):.0f} deg) after {attempt + 1} tries")
            return w
        raise RuntimeError("no spot found for the workpiece")

    def pose_msg(self, pose) -> PoseStamped:
        m = PoseStamped()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = float(pose[0]), float(pose[1])
        m.pose.orientation.z, m.pose.orientation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
        return m

    # ---- steps -------------------------------------------------------------------------------
    def place(self, w) -> None:
        ww = compose(self.world_map, w)
        self.target = None
        self.pub_place.publish(String(data=json.dumps({"kind": self.kind, "x": ww[0], "y": ww[1], "yaw": ww[2]})))
        self.wait_for(lambda: self.target is not None, "/sim/target_pose", 10.0)
        self.spin(1.0)  # let the costmaps see the table

    def navigate(self, pose) -> bool:
        goal = NavigateToPose.Goal()
        goal.pose = self.pose_msg(pose)
        gh = self.await_future(self.nav.send_goal_async(goal), 10.0)
        if gh is None or not gh.accepted:
            self.get_logger().error("Nav2 rejected the goal")
            return False
        try:
            res = self.await_future(gh.get_result_async(), 300.0)
        except Fell:
            gh.cancel_goal_async()
            raise
        if res is None:
            gh.cancel_goal_async()
            self.get_logger().error("Nav2 timed out")
            return False
        if res.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().error(f"Nav2 ended with status {res.status}")
            return False
        return True

    def target_error(self):
        """W in `base`: (x, y, yaw)."""
        p, q = self.target.pose.position, self.target.pose.orientation
        return p.x, p.y, _yaw(q)

    def face(self) -> bool:
        """Turn in place until W's yaw in `base` is within 0.1 rad (Phase1 turns right poorly
        below 0.3 rad/s, so keep the rate up and do the last bit left)."""
        t_end = self.now() + 40.0
        while self.now() < t_end:
            e = self.target_error()[2]
            if abs(e) < 0.1:
                break
            wz = math.copysign(min(0.6, max(0.35, 1.0 * abs(e))), e)
            self.send(0.0, 0.0, wz)
            self.spin(0.05)
        self.send()
        self.spin(1.0)
        e = self.target_error()
        self.log(f"facing: W in base ({e[0]:.2f}, {e[1]:.2f}) m, yaw {math.degrees(e[2]):+.1f} deg")
        return abs(e[2]) < 0.2

    def run_proc(self, args: list[str], tag: str, timeout: float) -> tuple[int, list[str]]:
        """Run a ros2 command, echoing its log; killed on a fall (-> Fell) or timeout (rc -9)."""
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                start_new_session=True)
        lines: list[str] = []

        def reader():
            for line in proc.stdout:
                line = line.rstrip()
                lines.append(line)
                msg = line.split("]: ", 1)[-1]
                self.get_logger().info(f"  [{tag}] {msg}")

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        t_end = time.time() + timeout
        while proc.poll() is None:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.fell or time.time() > t_end:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(5.0)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                th.join(2.0)
                if self.fell:
                    raise Fell()
                return -9, lines
        th.join(2.0)
        return proc.returncode, lines

    def leave(self) -> None:
        self.pub_mode.publish(String(data="walk"))
        self.wait_for(lambda: self.mode == "walk", "walk mode", 20.0)
        t_end = self.now() + self.g("leave") / 0.2
        while self.now() < t_end:
            self.send(-0.2)
            self.spin(0.05)
        self.send()
        self.spin(1.0)

    def recover(self) -> None:
        self.log("FALL: standing the robot up and folding the arm")
        self.send()
        self.pub_reset.publish(String(data="stand"))
        self.wait_for(lambda: self.mode == "walk", "walk after reset", 20.0)
        self.fell = False
        self.spin(2.0, check_fall=False)
        code, _ = self.mc.run([self.mc.joint_item(FOLDED)])
        self.log(f"fold after the fall: {error_name(code)}")
        self.spin(2.0, check_fall=False)
        # The sim reset is outside the robot's knowledge, so tell slam_toolbox where it stands now
        # (from GT, as the reset itself is). RKO-LIO may still have lost track during the tumble.
        here = compose(inverse(self.world_map), self.gt_pose())
        msg = PoseWithCovarianceStamped()
        msg.header = self.pose_msg(here).header
        msg.pose.pose = self.pose_msg(here).pose
        msg.pose.covariance[0] = msg.pose.covariance[7] = 0.01
        msg.pose.covariance[35] = 0.005
        self.pub_initialpose.publish(msg)
        self.log(f"relocalized at map ({here[0]:.2f}, {here[1]:.2f}, {math.degrees(here[2]):.0f} deg)")
        self.spin(2.0, check_fall=False)
        if self.fell:
            raise RuntimeError("fell again while standing still")

    # ---- one target ----------------------------------------------------------------------------
    def do_target(self, i: int, kind: str) -> dict:
        self.kind = kind
        rec = {"i": i + 1, "kind": kind, "falls": 0, "result": "FAIL", "max_mm": None, "rounds": None}
        t0 = self.now()
        w = self.pick()
        rec["W"] = w
        self.place(w)
        stand, stage, _ = self.poses_for(w)
        for attempt in range(self.g("retries") + 1):
            try:
                self.log(f"[{i + 1}] {kind}: NAV to the stage pose ({stage[0]:.2f}, {stage[1]:.2f})")
                if not self.navigate(stage):
                    continue
                self.log(f"[{i + 1}] {kind}: FACE")
                if not self.face():
                    continue
                self.log(f"[{i + 1}] {kind}: APPROACH")
                rc, lines = self.run_proc(["ros2", "run", "weld_demo", "approach", "--ros-args", "-p", f"kind:={kind}"],
                                          "approach", 240.0)
                rec["rounds"] = sum(1 for ln in lines if "round " in ln)
                if rc != 0:
                    self.get_logger().error(f"approach failed (rc {rc}); backing up and retrying")
                    self.leave()
                    continue
                self.log(f"[{i + 1}] {kind}: WELD")
                rc, lines = self.run_proc(["ros2", "run", "weld_demo", "weld_once", "--ros-args", "-p", f"kind:={kind}"],
                                          "weld", 600.0)
                for ln in lines:
                    if "RESULT" in ln and "max" in ln:
                        rec["max_mm"] = float(ln.split("max ")[1].split(" mm")[0])
                        rec["result"] = "PASS" if "PASS" in ln else "FAIL"
                self.log(f"[{i + 1}] {kind}: LEAVE")
                self.leave()
                break
            except Fell:
                rec["falls"] += 1
                self.recover()
        rec["sec"] = self.now() - t0
        return rec

    def run(self) -> list[dict]:
        self.log("waiting for /sim/gt_odom, /map, map -> base, Nav2, MoveIt ...")
        self.wait_for(lambda: self.gt is not None, "/sim/gt_odom")
        self.wait_for(lambda: self.map is not None, "/map", 120.0)
        self.wait_for(lambda: self.tf.can_transform("map", "base", Time()), "TF map -> base", 60.0)
        if not self.nav.wait_for_server(timeout_sec=60.0) or not self.plan.wait_for_server(timeout_sec=60.0):
            raise RuntimeError("Nav2 actions not available")
        self.world_map = compose(self.gt_pose(), inverse(self.map_pose()))
        self.log(f"world <- map: ({self.world_map[0]:.2f}, {self.world_map[1]:.2f}, "
                 f"{math.degrees(self.world_map[2]):.1f} deg)")
        if self.mode == "fallen":
            self.recover()
        kinds = (KINDS * ((self.g("targets") + len(KINDS) - 1) // len(KINDS)))[: self.g("targets")]
        self.rng.shuffle(kinds)
        results = []
        for i, kind in enumerate(kinds):
            rec = self.do_target(i, kind)
            results.append(rec)
            self.log(f"[{i + 1}] {kind}: {rec['result']}  max {rec['max_mm']} mm  falls {rec['falls']}"
                     f"  approach rounds {rec['rounds']}  {rec['sec']:.0f} s")
        self.pub_place.publish(String(data=json.dumps({"kind": "none"})))
        self.log("SUMMARY")
        for r in results:
            self.log(f"  {r['i']}. {r['kind']:6s} {r['result']}  max cross-track {r['max_mm']} mm"
                     f"  falls {r['falls']}  approach rounds {r['rounds']}  {r['sec']:.0f} s sim")
        n_pass = sum(r["result"] == "PASS" for r in results)
        self.log(f"  {n_pass}/{len(results)} passed (<= 10 mm)")
        return results


def main() -> None:
    rclpy.init()
    node = Demo()
    ok = False
    try:
        results = node.run()
        ok = all(r["result"] == "PASS" for r in results)
    except KeyboardInterrupt:
        pass
    finally:
        node.send()
        node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
