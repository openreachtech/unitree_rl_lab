"""Keep the map of a mapping run, and only its healthy part (doc/design/arm_moveit.md §7).

Several runs are stacked into one map: each run continues the pose graph the last one saved
(mapping.launch.py map_file_name:=...). A run can end in a fall, and the scans of a tipping robot
are skewed, so they must not reach the saved map. This node therefore

  * serializes slam_toolbox's pose graph every `period` s into numbered snapshots,
  * watches the trunk tilt on /sim/imu (ROS side only, as on a real robot),
  * at the end -- a message on /map_keeper/finish (std_msgs/Empty), shutdown (Ctrl-C / SIGTERM:
    `ros2 launch` escalates to SIGKILL ~10 s later, too soon for a large graph -- prefer the
    topic), or `fall_tilt_deg` exceeded -- promotes the newest snapshot
    taken at least `fall_margin` s before the fall (or a fresh one if there was none) to
    `<map>.posegraph/.data` and writes the occupancy grid `<map>.pgm/.yaml` alongside.

    ros2 run aliengo_z1_nav_bringup map_keeper --ros-args -p map:=/path/to/warehouse

The snapshots stay next to the map as <map>_snap<k>.* until the next run overwrites them.
"""

from __future__ import annotations

import math
import os
import shutil
import signal
import time

import rclpy
from rclpy.signals import SignalHandlerOptions
from rclpy.node import Node
from sensor_msgs.msg import Imu
from slam_toolbox.srv import SaveMap, SerializePoseGraph
from std_msgs.msg import Empty, String


class MapKeeper(Node):
    def __init__(self):
        super().__init__("map_keeper")
        self.declare_parameter("map", os.path.expanduser("~/isaacsim/maps/aliengo_warehouse"))
        self.declare_parameter("period", 20.0)  # s sim time between snapshots
        self.declare_parameter("fall_tilt_deg", 30.0)
        self.declare_parameter("fall_margin", 5.0)  # s: the last snapshot this long before a fall
        self.declare_parameter("snapshots", 4)
        self.map = os.path.abspath(os.path.expanduser(self.get_parameter("map").value))
        os.makedirs(os.path.dirname(self.map), exist_ok=True)
        self.serialize = self.create_client(SerializePoseGraph, "/slam_toolbox/serialize_map")
        self.save_map = self.create_client(SaveMap, "/slam_toolbox/save_map")
        self.snaps: list[tuple[float, str]] = []  # (sim time, path stem)
        self.k = 0
        self.fall_t: float | None = None
        self.last_t = 0.0
        self.next_snap: float | None = None
        self.finished = False
        self.pending = None  # snapshot request in flight
        self.create_subscription(Imu, "/sim/imu", self._on_imu, 20)
        self.finish_req = False
        self.create_subscription(Empty, "/map_keeper/finish", lambda _: setattr(self, "finish_req", True), 1)
        self.pub = self.create_publisher(String, "/map_keeper/status", 10)
        self.create_timer(1.0, self._tick)
        self.get_logger().info(f"keeping the map at {self.map}.*")

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_imu(self, m: Imu) -> None:
        q = m.orientation
        # angle between the trunk z axis and the world z axis
        cz = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, cz))))
        if self.fall_t is None and tilt > self.get_parameter("fall_tilt_deg").value:
            self.fall_t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self.get_logger().warn(f"fall at t={self.fall_t:.1f} s (tilt {tilt:.0f} deg): no more snapshots")

    def _wait(self, fut, timeout: float):
        """Block for a service response. Only from outside callbacks (finish): the node is
        spun here, so the response can arrive."""
        end = time.monotonic() + timeout
        while rclpy.ok() and not fut.done() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        return fut.result() if fut.done() else None

    def _request_snapshot(self):
        """Start serializing into the next snapshot slot; (future, stem, sim time). Serializing a
        large graph takes seconds, and it is the pose graph as of the request that is saved."""
        if not self.serialize.service_is_ready():
            self.get_logger().warn("/slam_toolbox/serialize_map not ready")
            return None
        stem = f"{self.map}_snap{self.k % self.get_parameter('snapshots').value}"
        self.k += 1
        return self.serialize.call_async(SerializePoseGraph.Request(filename=stem)), stem, self.now_s()

    def _on_snapshot(self, fut, stem: str, t: float) -> None:
        res = fut.result()
        if res is None or res.result != SerializePoseGraph.Response.RESULT_SUCCESS:
            self.get_logger().warn(f"snapshot {os.path.basename(stem)} failed")
            return
        self.snaps = [(ts, s) for ts, s in self.snaps if s != stem] + [(t, stem)]
        self.pub.publish(String(data=f"snapshot {stem} at {t:.1f}"))

    def _tick(self) -> None:
        if self.finished:
            return
        t = self.now_s()
        if t <= 0.0:
            return
        if self.next_snap is None:
            self.next_snap = t + self.get_parameter("period").value
        if self.fall_t is not None:
            self.finish()
            return
        if t >= self.next_snap and self.pending is None:
            req = self._request_snapshot()
            if req is not None:
                fut, stem, ts = req
                self.pending = fut
                fut.add_done_callback(lambda f, s=stem, ts=ts: (self._on_snapshot(f, s, ts),
                                                                setattr(self, "pending", None)))
            self.next_snap = t + self.get_parameter("period").value

    def finish(self) -> None:
        """Promote the right snapshot to the map files and write the occupancy grid."""
        if self.finished:
            return
        self.finished = True
        log = self.get_logger()
        if self.pending is not None:
            self._wait(self.pending, 120.0)
        if self.fall_t is None:
            stem = None
            req = self._request_snapshot()
            if req is not None:
                fut, cand, ts = req
                res = self._wait(fut, 120.0)
                if res is not None and res.result == SerializePoseGraph.Response.RESULT_SUCCESS:
                    stem = cand
        else:
            ok = [(t, s) for t, s in self.snaps if t <= self.fall_t - self.get_parameter("fall_margin").value]
            stem = max(ok)[1] if ok else None
        if stem is None:
            log.error("no healthy snapshot: the map files are left as they were")
            return
        for ext in (".posegraph", ".data"):
            shutil.copyfile(stem + ext, self.map + ext)
        log.info(f"map <- {os.path.basename(stem)} ({'fall at %.1f s' % self.fall_t if self.fall_t else 'end of run'})")
        # The occupancy grid comes from the live map: after a fall it also holds the fall's
        # scans, so it is only written when the run ended cleanly. (Reload the pose graph to get
        # a clean grid after a fall.)
        if self.fall_t is None:
            res = self._wait(self.save_map.call_async(SaveMap.Request(name=String(data=self.map))), 60.0)
            log.info(f"occupancy grid {self.map}.pgm/.yaml: {'ok' if res is not None and res.result == 0 else 'FAILED'}")
        self.pub.publish(String(data="done"))


def main() -> None:
    # Keep the context alive on Ctrl-C / SIGTERM so the final save can still call slam_toolbox.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = MapKeeper()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        while rclpy.ok() and not node.finished and not node.finish_req:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        node.get_logger().info("stopping: final save")
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    node.finish()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
