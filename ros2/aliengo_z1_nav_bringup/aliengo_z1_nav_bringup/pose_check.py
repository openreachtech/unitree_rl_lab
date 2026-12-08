"""Sim-only: how far odometry and SLAM are from the truth (doc/design/arm_moveit.md §7).

Every `period` s of sim time, compares with /sim/gt_odom (world -> base, made relative to the
first GT pose, which is where map and odom start):
  odom  TF odom -> base   (RKO-LIO alone)
  map   TF map  -> base   (slam_toolbox on top)
and logs position error (m) and yaw error (deg). Run in the mapping session:

    ros2 run aliengo_z1_nav_bringup pose_check --ros-args -p use_sim_time:=true

With continue:=true runs the map frame is the FIRST run's start, which is the same spawn pose.
"""

import math

import rclpy
from rclpy.executors import ExternalShutdownException
import tf2_ros
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.time import Time


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PoseCheck(Node):
    def __init__(self):
        super().__init__("pose_check")
        self.declare_parameter("period", 10.0)
        self.buf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.buf, self)
        self.gt0 = None
        self.gt = None
        self.worst = {"odom": (0.0, 0.0), "map": (0.0, 0.0)}
        self.create_subscription(Odometry, "/sim/gt_odom", self._on_gt, 10)
        self.create_timer(self.get_parameter("period").value, self._tick)

    def _on_gt(self, m: Odometry) -> None:
        p, q = m.pose.pose.position, m.pose.pose.orientation
        g = (p.x, p.y, _yaw(q))
        if self.gt0 is None:
            self.gt0 = g
        self.gt = g

    def _rel_gt(self):
        x0, y0, a0 = self.gt0
        dx, dy = self.gt[0] - x0, self.gt[1] - y0
        c, s = math.cos(a0), math.sin(a0)
        return c * dx + s * dy, -s * dx + c * dy, math.remainder(self.gt[2] - a0, 2 * math.pi)

    def _tick(self) -> None:
        if self.gt is None:
            return
        gx, gy, ga = self._rel_gt()
        out = [f"gt ({gx:+6.2f},{gy:+6.2f}, {math.degrees(ga):+6.1f} deg)"]
        for frame in ("odom", "map"):
            try:
                t = self.buf.lookup_transform(frame, "base", Time())
            except tf2_ros.TransformException:
                out.append(f"{frame}: --")
                continue
            tr = t.transform.translation
            dp = math.hypot(tr.x - gx, tr.y - gy)
            da = math.degrees(math.remainder(_yaw(t.transform.rotation) - ga, 2 * math.pi))
            w = self.worst[frame]
            self.worst[frame] = (max(w[0], dp), max(w[1], abs(da)))
            out.append(f"{frame} err {dp:5.2f} m {da:+5.1f} deg (worst {self.worst[frame][0]:.2f} m"
                       f" {self.worst[frame][1]:.1f} deg)")
        self.get_logger().info("  ".join(out))


def main() -> None:
    rclpy.init()
    try:
        rclpy.spin(PoseCheck())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:  # launch's SIGINT can invalidate the context mid-wait
        if rclpy.ok():
            raise


if __name__ == "__main__":
    main()
