"""elevation_mapping_cupy's map for g1_ctrl's G1-Fpm policy (g1_ctrl cannot read GridMap).

  in   /elevation_mapping_node/elevation_map_raw (odom), TF odom -> pelvis / ankle_roll_links
  out  /fpm/map   PointCloud2 (odom), 50 Hz: training's 2.8 m grid around the pelvis, x outer
       /fpm/pose  PoseStamped, odom -> pelvis

Cells without a valid height read the lowest sole, training's fill. Nothing is published while
the map is over 1 s old; g1_ctrl then reads flat ground with a warning. GridMap is read as in
tsubame_robot's height_map_obs: index (i, j) runs along -x / -y from the map's +x/+y corner.
"""
import time

import numpy as np
from geometry_msgs.msg import PoseStamped
from grid_map_msgs.msg import GridMap
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

RESOLUTION = 0.05
SIZE = 2.8
SOLE_HEIGHT = 0.035  # fpm_env_cfg.SOLE_HEIGHT
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


class FpmMap(Node):
    def __init__(self):
        super().__init__("fpm_map")
        self.msg, self.received = None, 0.0
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.map_pub = self.create_publisher(PointCloud2, "fpm/map", 1)
        self.pose_pub = self.create_publisher(PoseStamped, "fpm/pose", 1)
        self.create_subscription(GridMap, "/elevation_mapping_node/elevation_map_raw", self.on_map, 1)
        self.create_timer(0.02, self.on_timer)
        m = round(SIZE / RESOLUTION)
        self.dx, self.dy = np.meshgrid(*[np.arange(-(m // 2), m - m // 2) * RESOLUTION] * 2, indexing="ij")

    def on_map(self, msg):
        self.msg, self.received = msg, time.monotonic()

    def on_timer(self):
        msg = self.msg
        if msg is None or time.monotonic() - self.received > 1.0:
            return
        try:
            pelvis = self.tf.lookup_transform("odom", "pelvis", Time())
            sole = min(self.tf.lookup_transform("odom", f, Time()).transform.translation.z for f in FEET) - SOLE_HEIGHT
        except TransformException:
            return
        layer = lambda name: np.asarray(msg.data[msg.layers.index(name)].data, np.float32)
        n = round(np.sqrt(len(msg.data[0].data)))
        h = np.where(layer("is_valid") > 0.5, layer("elevation"), np.nan).reshape(n, n, order="F")

        t = pelvis.transform.translation
        x = np.round(t.x / RESOLUTION) * RESOLUTION + self.dx
        y = np.round(t.y / RESOLUTION) * RESOLUTION + self.dy
        c, r = msg.info.pose.position, msg.info.resolution
        i = np.floor((c.x + n * r / 2 - x) / r).astype(int)
        j = np.floor((c.y + n * r / 2 - y) / r).astype(int)
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        z = np.full(x.shape, np.nan, np.float32)
        z[ok] = h[i[ok], j[ok]]
        z = np.where(np.isnan(z), sole, z)

        header = Header(stamp=self.get_clock().now().to_msg(), frame_id="odom")
        self.map_pub.publish(point_cloud2.create_cloud_xyz32(header, np.stack([x, y, z], -1).reshape(-1, 3)))
        pose = PoseStamped(header=header)
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = t.x, t.y, t.z
        pose.pose.orientation = pelvis.transform.rotation
        self.pose_pub.publish(pose)
