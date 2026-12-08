"""/scan_raw -> /scan with "no return" made "free up to the clearing range".

pointcloud_to_laserscan reports a bearing with no point in the height band as inf. slam_toolbox
(Karto) skips inf readings entirely, so an open hall whose walls are beyond the band's reach
never turns free: in the warehouse (32 x 54 m) the first run mapped 42 % of a small corner and
Nav2 could not plan into the unknown rest (M3, 2026-12-08). Karto does trace free space up to
max_laser_range for a finite reading beyond it, so inf becomes `fill` (just under the scan's
range_max, above slam's max_laser_range): free up to max_laser_range, no endpoint marked.

Valid in the sim, where the MID-360 sees every bearing (the robot is transparent to the rays) and
a bearing empty in the band really is empty out to the sensor range.
"""

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class ScanFill(Node):
    def __init__(self):
        super().__init__("scan_fill")
        self.pub = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan_raw", self._on_scan, qos_profile_sensor_data)

    def _on_scan(self, msg: LaserScan) -> None:
        fill = msg.range_max - 0.05
        msg.ranges = [fill if math.isinf(r) else r for r in msg.ranges]
        self.pub.publish(msg)


def main() -> None:
    rclpy.init()
    try:
        rclpy.spin(ScanFill())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:  # launch's SIGINT can invalidate the context mid-wait
        if rclpy.ok():
            raise


if __name__ == "__main__":
    main()
