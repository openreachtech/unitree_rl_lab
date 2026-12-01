"""The height map of g1_ctrl's G1-Fpm policy: training's OdomElevationMap, fed by DLIO.

  in   /dlio/odom_node/pointcloud/deskewed   (odom; DLIO's full-rate cloud, map/dense/filtered false)
       TF odom -> pelvis, odom -> {left,right}_ankle_roll_link   (DLIO + g1_state + robot_state_publisher)
  out  /fpm/map   PointCloud2 in odom, 50 Hz: the m x m grid as points (x, y, z), x outer
       /fpm/pose  PoseStamped, odom -> pelvis, stamped with the same time

As in training (mdp/lidar_elevation_map.py): a 5 cm odom-aligned square grid, 2.8 m across,
recentred on the pelvis by whole cells; each cloud's highest return per cell replaces the held
value, and a cell keeps it until a new return lands. A cell nothing has reached reads the
lowest sole (ankle_roll_link - SOLE_HEIGHT), which is training's fill. g1_ctrl reads the grid
at the predicted footholds as ``pelvis_z - z - offset``.
"""
import numpy as np
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

RESOLUTION = 0.05
SIZE = 2.8
SOLE_HEIGHT = 0.035  # fpm_env_cfg.SOLE_HEIGHT: sole below the ankle_roll_link origin
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
PERIOD_S = 0.02


class FpmMap(Node):
    def __init__(self):
        super().__init__("fpm_map")
        self.m = round(SIZE / RESOLUTION)
        self.z = np.zeros((self.m, self.m), np.float32)
        self.has = np.zeros((self.m, self.m), bool)
        self.origin = None  # odom cell of grid [0, 0]
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.map_pub = self.create_publisher(PointCloud2, "fpm/map", 1)
        self.pose_pub = self.create_publisher(PoseStamped, "fpm/pose", 1)
        self.create_subscription(PointCloud2, "dlio/odom_node/pointcloud/deskewed", self.on_cloud, qos_profile_sensor_data)
        self.create_timer(PERIOD_S, self.on_timer)
        ar = (np.arange(self.m) * RESOLUTION).astype(np.float32)
        self.grid_dx, self.grid_dy = np.meshgrid(ar, ar, indexing="ij")

    def _recentre(self, xy):
        origin = np.round(np.asarray(xy) / RESOLUTION).astype(int) - self.m // 2
        if self.origin is None:
            self.origin = origin
            return
        sx, sy = origin - self.origin
        if sx == 0 and sy == 0:
            return
        self.z = np.roll(self.z, (-sx, -sy), axis=(0, 1))
        self.has = np.roll(self.has, (-sx, -sy), axis=(0, 1))
        # the cells that wrapped around are new ground
        if sx > 0:
            self.has[-sx:, :] = False
        elif sx < 0:
            self.has[:-sx, :] = False
        if sy > 0:
            self.has[:, -sy:] = False
        elif sy < 0:
            self.has[:, :-sy] = False
        self.origin = origin

    def on_cloud(self, msg):
        if self.origin is None:
            return
        # read_points, not read_points_numpy: DLIO's cloud mixes float and int fields
        p = point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
        if p.size == 0:
            return
        p = np.stack([p["x"], p["y"], p["z"]], axis=-1)
        cell = np.round(p[:, :2] / RESOLUTION).astype(int) - self.origin
        ok = ((cell >= 0) & (cell < self.m)).all(axis=1)
        flat = cell[ok, 0] * self.m + cell[ok, 1]
        zmax = np.full(self.m * self.m, -np.inf, np.float32)
        np.maximum.at(zmax, flat, p[ok, 2].astype(np.float32))
        new = np.isfinite(zmax).reshape(self.m, self.m)
        self.z[new] = zmax.reshape(self.m, self.m)[new]
        self.has |= new

    def on_timer(self):
        try:
            pelvis = self.tf_buffer.lookup_transform("odom", "pelvis", Time())
            soles = [self.tf_buffer.lookup_transform("odom", f, Time()).transform.translation.z for f in FEET]
        except TransformException:
            return
        t = pelvis.transform.translation
        self._recentre((t.x, t.y))
        fill = min(soles) - SOLE_HEIGHT

        header = Header(stamp=self.get_clock().now().to_msg(), frame_id="odom")
        x0, y0 = self.origin * RESOLUTION
        z = np.where(self.has, self.z, np.float32(fill))
        pts = np.stack([x0 + self.grid_dx, y0 + self.grid_dy, z], axis=-1).reshape(-1, 3)
        self.map_pub.publish(point_cloud2.create_cloud_xyz32(header, pts))

        pose = PoseStamped(header=header)
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = t.x, t.y, t.z
        pose.pose.orientation = pelvis.transform.rotation
        self.pose_pub.publish(pose)
