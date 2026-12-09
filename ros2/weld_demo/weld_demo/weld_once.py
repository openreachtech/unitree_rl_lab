"""Weld one workpiece and measure the TCP path error (doc/design/arm_moveit.md M2, §9).

    ros2 run weld_demo weld_once --ros-args -p kind:=circle -p table_height:=0.05

Needs move_group (aliengo_z1_moveit_config arm.launch.py hardware:=isaac) and the Isaac bridge
(scripts/ros2/play_ros2_arm.py --target <kind>), which publishes where the workpiece is:

  /sim/target_pose  geometry_msgs/PoseStamped  workpiece frame W in `base` (GT, stands in for perception)
  /sim/tcp_pose     geometry_msgs/PoseStamped  torch TCP in `base` (GT, evaluation only)
  -> /sim/torch     std_msgs/Bool              torch on/off (Isaac draws the bead)
  -> /weld/seam, /weld/bead  visualization_msgs/Marker  ideal seam and the GT TCP trace, for RViz

Sequence (§9): table + workpiece into the planning scene -> PTP ready -> PTP to 3 cm before the
seam start (joint goal from IK) -> LIN to the start -> torch on -> the seam as one Pilz
MoveGroupSequence (LIN / CIRC) at the weld speed -> torch off -> LIN back 3 cm -> PTP ready -> folded.

The torch roll is free (round torch). At every key pose the roll whose IK solution is nearest to the
previous one is used, so the wrist does not wind up around the square / circle.
"""

from __future__ import annotations

import math
import statistics
import time

import rclpy
from geometry_msgs.msg import Point, PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker

from . import workpieces as wpc
from .moveit_client import ARM_JOINTS, FOLDED, FRAME, READY, MoveItClient, error_name, from_msg

APPROACH = 0.03  # m before the seam start / after its end, along the torch axis
ROLLS = [2 * math.pi * k / 24 for k in range(24)]


class WeldOnce(Node):
    def __init__(self):
        super().__init__("weld_once")
        self.declare_parameter("kind", "line")
        self.declare_parameter("table_height", wpc.TABLE_HEIGHT)
        # Pilz cartesian limit max_trans_vel 0.1 m/s x 0.1 = 10 mm/s (§5.4).
        self.declare_parameter("weld_scaling", 0.1)
        self.mc = MoveItClient(self)
        self.target: wpc.Pose | None = None
        self.w_plan: wpc.Pose | None = None  # W in `base` when the seam was planned
        self.tcp_trace: list[tuple[float, wpc.Vec]] = []
        self.recording = False
        self.create_subscription(PoseStamped, "/sim/target_pose", self._on_target, 10)
        self.create_subscription(PoseStamped, "/sim/tcp_pose", self._on_tcp, 50)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_torch = self.create_publisher(Bool, "/sim/torch", latched)
        self.pub_seam = self.create_publisher(Marker, "/weld/seam", latched)
        self.pub_bead = self.create_publisher(Marker, "/weld/bead", latched)

    def _on_target(self, msg: PoseStamped) -> None:
        self.target = from_msg(msg.pose)

    def _on_tcp(self, msg: PoseStamped) -> None:
        """While the torch is on: the TCP relative to the workpiece, mapped back into `base` as it
        was at planning time (W_plan * W_now^-1 * tcp). If the clamped trunk moves (F1), the error
        shows up here; in `base` alone it would not."""
        if self.recording and self.target is not None and self.w_plan is not None:
            p = msg.pose.position
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            rel = self.w_plan.compose(self.target.inverse())
            self.tcp_trace.append((t, rel.compose(wpc.Pose((p.x, p.y, p.z))).p))

    def torch(self, on: bool) -> None:
        self.recording = on
        self.pub_torch.publish(Bool(data=on))

    def marker(self, pub, points: list[wpc.Vec], rgba, width: float, ns: str) -> None:
        m = Marker(ns=ns, id=0, type=Marker.LINE_STRIP, action=Marker.ADD)
        m.header.frame_id = FRAME
        m.scale.x = width
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        m.pose.orientation.w = 1.0
        m.points = [Point(x=p[0], y=p[1], z=p[2]) for p in points]
        pub.publish(m)

    # ---- planning helpers --------------------------------------------------------------------
    def best_roll(self, pose: wpc.Pose, seed: list[float]) -> tuple[wpc.Pose, list[float]] | None:
        """The roll of `pose` whose IK solution (seeded with `seed`) is nearest to `seed`."""
        best = None
        for r in ROLLS:
            cand = wpc.with_roll(pose, r)
            q = self.mc.ik(cand, JointState(name=ARM_JOINTS, position=seed), timeout=0.1)
            if q is None:
                continue
            d = max(abs(a - b) for a, b in zip(q, seed))
            if best is None or d < best[0]:
                best = (d, cand, q)
        return None if best is None else (best[1], best[2])

    def run_step(self, label: str, items, check: bool = True) -> bool:
        t0 = time.time()
        code, dur = self.mc.run(items)
        ok = code == 1
        msg = f"{label}: {error_name(code)} (trajectory {dur:.1f} s, wall {time.time() - t0:.1f} s)"
        if ok:
            self.get_logger().info(msg)
        else:
            self.get_logger().error(msg)
        return ok or not check

    def wait_inputs(self) -> None:
        log = self.get_logger().info
        log("waiting for /sim/target_pose ...")
        while rclpy.ok() and self.target is None:
            rclpy.spin_once(self, timeout_sec=0.1)

    # ---- main --------------------------------------------------------------------------------
    def weld(self) -> bool:
        log = self.get_logger().info
        kind = self.get_parameter("kind").value
        h = self.get_parameter("table_height").value
        scaling = self.get_parameter("weld_scaling").value
        self.wait_inputs()
        W = self.w_plan = self.target
        wp = wpc.make(kind)
        log(f"{kind}: W in base at ({W.p[0]:.3f}, {W.p[1]:.3f}, {W.p[2]:.3f}), {len(wp.segments)} segments")

        if not self.mc.clear_world():
            self.get_logger().warn("could not clear the planning scene")
        if not self.mc.set_objects([wpc.floor_box(h), wpc.table_box(h)] + wp.parts, W):
            self.get_logger().error("apply_planning_scene failed")
            return False
        path_b = [W.compose(wpc.Pose(p)).p for p in wp.path]
        self.marker(self.pub_seam, path_b, (0.1, 0.6, 1.0, 0.8), 0.003, "seam")

        # Key poses in base, rolls chosen for continuity. The approach is the start pulled back along
        # the torch with the same roll, so the LIN down to the start only translates.
        keys = [W.compose(wp.start)] + [W.compose(s.goal) for s in wp.segments]
        chosen, seed = [None], READY
        for i, k in enumerate(keys):
            r = self.best_roll(k, seed)
            if r is None:
                self.get_logger().error(f"key pose {i + 1} unreachable: {k.p}")
                return False
            chosen.append(r[0])
            seed = r[1]
            if i == 0:
                q_start = r[1]
        start = chosen[1]
        chosen[0] = wpc.Pose(wpc.sub(start.p, wpc.scale(start.axis(2), APPROACH)), start.q)
        q_approach = self.mc.ik(chosen[0], JointState(name=ARM_JOINTS, position=q_start), timeout=0.1)
        if q_approach is None:
            self.get_logger().error(f"approach pose unreachable: {chosen[0].p}")
            return False
        end = chosen[-1]
        retreat = wpc.Pose(wpc.sub(end.p, wpc.scale(end.axis(2), APPROACH)), end.q)

        mc = self.mc
        if not self.run_step("PTP ready", [mc.joint_item(READY)]):
            return False
        if not self.run_step("PTP approach", [mc.joint_item(q_approach)]):
            return False
        # Joint goal: for a pose goal Pilz re-solved the end pose on another IK branch (crouched).
        if not self.run_step("LIN to start", [mc.joint_item(q_start, 0.1, "LIN")]):
            return False

        items = []
        for seg, goal in zip(wp.segments, chosen[2:]):
            center = W.compose(wpc.Pose(seg.center)).p if seg.center is not None else None
            items.append(mc.pose_item(seg.kind, goal, scaling, center=center))
        self.torch(True)
        ok = self.run_step(f"seam ({len(items)} items)", items)
        # Let the last TCP samples arrive.
        t_end = time.time() + 0.5
        while time.time() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)
        self.torch(False)

        self.run_step("LIN retreat", [mc.pose_item("LIN", retreat, 0.1)], check=False)
        self.run_step("PTP ready", [mc.joint_item(READY)], check=False)
        self.run_step("PTP folded", [mc.joint_item(FOLDED)], check=False)

        self.report(kind, path_b)
        return ok

    def report(self, kind: str, path_b: list[wpc.Vec]) -> None:
        log = self.get_logger().info
        trace = self.tcp_trace
        if len(trace) < 2:
            self.get_logger().error("no /sim/tcp_pose samples recorded (is Isaac running?)")
            return
        pts = [p for _, p in trace]
        self.marker(self.pub_bead, pts, (1.0, 0.4, 0.0, 1.0), 0.006, "bead")
        offs = [wpc.offset_to_path(p, path_b) for p in pts[::4]]
        errs = [wpc.norm(o) for o in offs]
        dur = trace[-1][0] - trace[0][0]
        length = sum(wpc.norm(wpc.sub(b, a)) for a, b in zip(pts[:-1], pts[1:]))
        rms = math.sqrt(sum(e * e for e in errs) / len(errs))
        log(f"RESULT {kind}: {len(trace)} samples over {dur:.1f} s sim, TCP path {length * 1000:.0f} mm"
            f" ({length / dur * 1000:.1f} mm/s); cross-track error max {max(errs) * 1000:.2f} mm,"
            f" mean {statistics.mean(errs) * 1000:.2f} mm, rms {rms * 1000:.2f} mm"
            f" -> {'PASS' if max(errs) <= 0.01 else 'FAIL'} (<= 10 mm)")
        mean = [statistics.mean(o[i] for o in offs) * 1000 for i in range(3)]
        log(f"  mean offset from the seam in base: ({mean[0]:+.2f}, {mean[1]:+.2f}, {mean[2]:+.2f}) mm")


def main():
    rclpy.init()
    node = WeldOnce()
    ok = node.weld()
    node.destroy_node()
    rclpy.shutdown()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
