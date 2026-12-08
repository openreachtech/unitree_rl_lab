"""Reachability sweep: table height x workpiece pose in front of the trunk, per workpiece
(doc/design/arm_moveit.md M2, M3).

Runs against move_group (mock hardware is enough, no Isaac):

    ros2 launch aliengo_z1_moveit_config arm.launch.py rviz:=false
    ros2 run weld_demo reach_check --ros-args -p heights:="[0.3, 0.4, 0.5]" -p distances:="[0.5, 0.6]"

For each (table top height above the ground, workpiece distance in front of `base`, lateral
offset `lateral`, yaw `yaws`) it puts the
table and workpiece into the planning scene and solves collision-aware IK along the whole seam,
seeding each pose with the previous solution, as a Pilz LIN/CIRC would. Reported per workpiece:
reached poses / total, and the largest joint jump between neighbouring poses (a jump means the IK
switched branches, which a continuous LIN cannot do).
"""

from __future__ import annotations

import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from . import workpieces as wpc
from .moveit_client import ARM_JOINTS, READY, MoveItClient

APPROACH = 0.03


class ReachCheck(Node):
    def __init__(self):
        super().__init__("reach_check")
        self.declare_parameter("heights", [0.30, 0.40, 0.50])
        self.declare_parameter("distances", [0.50, 0.55, 0.60, 0.65])
        self.declare_parameter("lateral", [0.0])  # W's y in `base` (m)
        self.declare_parameter("yaws", [0.0])  # W's yaw in `base` (rad)
        self.declare_parameter("kinds", ["line", "square", "circle"])
        # World height of `base` while working: 0.42 m in F0 (spawn height), ~0.395 m standing on the
        # walking policy (F1, M3).
        self.declare_parameter("base_height", 0.42)
        # Search the torch roll (free: the torch is round) in this many steps, nearest-first to the
        # previous pose's roll. 1 = keep x along the travel direction.
        self.declare_parameter("roll_steps", 1)
        self.declare_parameter("verbose", False)
        self.mc = MoveItClient(self)

    def seam_ok(self, wp: wpc.Workpiece, w_in_base: wpc.Pose) -> tuple[int, int, float]:
        poses = [w_in_base.compose(p) for p in wp.poses]
        approach = w_in_base.compose(wp.start)
        approach = wpc.Pose(wpc.sub(approach.p, wpc.scale(approach.axis(2), APPROACH)), approach.q)
        steps = self.get_parameter("roll_steps").value
        rolls = [2 * math.pi * k / steps for k in range(steps)]
        seed, roll = READY, 0.0
        ok, jump, fails = 0, 0.0, []
        for i, pose in enumerate([approach] + poses):
            order = sorted(rolls, key=lambda r: abs(math.remainder(r - roll, 2 * math.pi)))
            for r in order:
                q = self.mc.ik(wpc.with_roll(pose, r), JointState(name=ARM_JOINTS, position=seed))
                # Along the seam, accept only solutions continuous with the previous one.
                if q is not None and (i <= 1 or max(abs(a - b) for a, b in zip(q, seed)) < 0.5):
                    break
            else:
                q = None
            if q is None:
                fails.append(i)
                continue
            ok += 1
            if i > 1:
                jump = max(jump, max(abs(a - b) for a, b in zip(q, seed)))
            seed, roll = q, r
        if self.get_parameter("verbose").value:
            self.get_logger().info(f"  {wp.kind}: failed pose indices {fails}")
        return ok, len(poses) + 1, jump

    def sweep(self) -> None:
        heights = self.get_parameter("heights").value
        dists = self.get_parameter("distances").value
        kinds = self.get_parameter("kinds").value
        lateral = self.get_parameter("lateral").value
        yaws = self.get_parameter("yaws").value
        base_h = self.get_parameter("base_height").value
        log = self.get_logger().info
        log(f"{'h[m]':>5} {'d[m]':>5} {'y[m]':>5} {'yaw':>5}  " + "  ".join(f"{k:>18}" for k in kinds))
        for h in heights:
            for yaw in yaws:
                for y in lateral:
                    for d in dists:
                        w = wpc.Pose((d, y, h - base_h), wpc.quat_from_yaw(yaw))
                        cells = []
                        for k in kinds:
                            wp = wpc.make(k)
                            self.mc.set_objects([wpc.table_box(h)] + wp.parts, w)
                            ok, n, jump = self.seam_ok(wp, w)
                            cells.append(f"{ok:>3}/{n:<3} jump {jump:4.2f}")
                        log(f"{h:5.2f} {d:5.2f} {y:+5.2f} {yaw:+5.2f}  " + "  ".join(f"{c:>18}" for c in cells))
        self.mc.set_objects([], w)


def main():
    rclpy.init()
    node = ReachCheck()
    node.sweep()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
