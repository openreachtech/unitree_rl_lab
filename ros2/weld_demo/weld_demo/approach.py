"""Walk up to the workpiece and pin the trunk there (doc/design/arm_moveit.md §6, §7, M3).

    ros2 run weld_demo approach --ros-args -p kind:=circle

The goal: workpiece frame W at (d, 0) in front of the trunk, its yaw 0 in `base`. The window
around it is per workpiece (WINDOWS, from reach_check with the walking stance's trunk height). Reads /sim/target_pose (GT, stands
in for perception), drives /cmd_vel, then asks the bridge for /sim/mode work and waits for
/sim/mode_state work.

The leg policy does not walk below ~0.2 m/s and moves in whole steps (a 0.25 m/s pulse of any
length moves the trunk 0 to 15 cm; M3, 2026-12-08), so it cannot creep the last centimeters.
Instead each round walks in from behind the goal at v_approach (a speed it tracks), steering y and
yaw on the way, and drops the command `coast` m before the goal. Then it stands, settles and
measures. Inside the reach window: pin. Otherwise back up `backoff` m and go again. Where the trunk
ends up scatters by about +-5 cm in x round to round (it may step back while settling), so the
coast is a fixed mean and a miss is simply retried.
"""

from __future__ import annotations

import math
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String


# kind: (goal d, half-width in x) in m. reach_check, table 0.40 m, trunk 0.395 m, all of
# y +-4 cm x yaw +-0.08 rad reached (M3, 2026-12-08).
WINDOWS = {
    "line": (0.52, 0.06),
    "square": (0.49, 0.025),
    "circle": (0.52, 0.035),
}


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Approach(Node):
    def __init__(self):
        super().__init__("approach")
        p = self.declare_parameter
        p("kind", "square")  # picks d and tol_x from WINDOWS
        p("d", -1.0)  # W origin ahead of the trunk (m); < 0: from WINDOWS
        p("tol_x", -1.0)  # m; < 0: from WINDOWS
        p("tol_y", 0.035)
        p("tol_yaw", 0.07)  # rad
        p("v_approach", 0.35)  # m/s, tracked well by the policy
        p("coast", 0.02)  # m the trunk travels on average after the command drops
        p("backoff", 0.30)  # m behind the goal to restart from
        p("vy_max", 0.3)
        p("w_max", 0.6)
        p("gain", 1.5)  # 1/s, y and yaw steering
        p("settle", 1.5)  # s standing before measuring
        p("rounds", 8)
        p("work", True)  # pin the trunk at the end
        self.g = lambda n: self.get_parameter(n).value
        d, tol = WINDOWS[self.g("kind")]
        self.d = self.g("d") if self.g("d") >= 0 else d
        self.tol_x = self.g("tol_x") if self.g("tol_x") >= 0 else tol
        self.target: PoseStamped | None = None
        self.mode: str | None = None
        self.create_subscription(PoseStamped, "/sim/target_pose", lambda m: setattr(self, "target", m), 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/sim/mode_state", lambda m: setattr(self, "mode", m.data), latched)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_mode = self.create_publisher(String, "/sim/mode", 10)

    # ---- helpers -----------------------------------------------------------------------------
    def now(self) -> float:
        """Sim time from the target stamps (the bridge publishes them at the state rate)."""
        st = self.target.header.stamp
        return st.sec + st.nanosec * 1e-9

    def wait(self, sec: float) -> None:
        end = self.now() + sec
        while self.now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def error(self) -> tuple[float, float, float]:
        p, q = self.target.pose.position, self.target.pose.orientation
        return p.x - self.d, p.y, _yaw(q)

    def ok(self, e) -> list[bool]:
        tol = (self.tol_x, self.g("tol_y"), self.g("tol_yaw"))
        return [abs(v) <= t for v, t in zip(e, tol)]

    def send(self, vx: float, vy: float, wz: float) -> None:
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
        self.pub_cmd.publish(t)

    def fmt(self, e) -> str:
        return f"x {e[0] * 100:+.1f} cm  y {e[1] * 100:+.1f} cm  yaw {math.degrees(e[2]):+.1f} deg"

    # ---- one round ---------------------------------------------------------------------------
    def drive(self, x_stop: float, vx: float) -> float:
        """Walk at vx along x (y, yaw steered) until W's x error crosses x_stop. Returns the error
        when the command dropped."""
        ky, kw = self.g("gain"), self.g("gain")
        vy_max, w_max = self.g("vy_max"), self.g("w_max")
        t_end = self.now() + 20.0
        e = self.error()
        while self.now() < t_end:
            e = self.error()
            if (vx > 0 and e[0] <= x_stop) or (vx < 0 and e[0] >= x_stop):
                break
            vy = max(-vy_max, min(vy_max, ky * e[1]))
            wz = max(-w_max, min(w_max, kw * e[2]))
            self.send(vx, vy, wz)
            rclpy.spin_once(self, timeout_sec=0.02)
        self.send(0, 0, 0)
        return e[0]

    def run(self) -> bool:
        log = self.get_logger()
        while self.target is None:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.mode == "work":
            log.info("trunk is pinned (work); asking for walk first")
            self.pub_mode.publish(String(data="walk"))
            while self.mode != "walk":
                rclpy.spin_once(self, timeout_sec=0.05)
        t0 = self.now()
        v, coast, backoff = self.g("v_approach"), self.g("coast"), self.g("backoff")
        e = self.error()
        log.info(f"{self.g('kind')}: goal d {self.d:.3f} m +- {self.tol_x * 100:.1f} cm;  start  {self.fmt(e)}")
        done = False
        for r in range(self.g("rounds")):
            if e[0] < backoff * 0.5:  # too close (or past): back up first
                self.drive(backoff, -v)
                self.wait(self.g("settle"))
            dropped = self.drive(coast, v)
            self.wait(self.g("settle"))
            e = self.error()
            went = dropped - e[0]
            done = all(self.ok(e))
            log.info(f"round {r + 1}: {self.fmt(e)}  (coasted {went * 100:.1f} cm){'  OK' if done else ''}")
            if done:
                break
        if not done:
            log.error("did not converge")
            return False
        if self.g("work"):
            self.pub_mode.publish(String(data="work"))
            while self.mode != "work":
                rclpy.spin_once(self, timeout_sec=0.05)
            self.wait(0.5)
            e = self.error()
            log.info(f"pinned: {self.fmt(e)}{'' if all(self.ok(e)) else '  (outside tolerance after settling)'}")
        log.info(f"approach took {self.now() - t0:.1f} s sim time")
        return True


def main() -> None:
    rclpy.init()
    node = Approach()
    ok = node.run()
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
