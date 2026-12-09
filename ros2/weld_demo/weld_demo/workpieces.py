"""Welding workpieces: geometry and seams (doc/design/arm_moveit.md §5).

Pure Python on purpose: the Isaac bridge (scripts/ros2/play_ros2_arm.py, py3.11, no ROS packages)
imports this file to spawn the same shapes the ROS side plans around, so there is one definition.

Frames
  W  workpiece frame: origin on the table top at the workpiece center, z up. The robot approaches
     from W's -x side (it stands at W -x, facing +x).
  T  torch/TCP frame (URDF link `tcp`): z = torch axis, out of the nozzle, i.e. pointing INTO the
     seam; x = travel direction along the seam; y = z cross x.

Seams are fillet welds in an inside corner between a part face (outward normal n) and the
surface below (normal +z). The torch sits in the plane spanned by n and z at `work_angle` from the
lower surface, with no travel angle (v1, §5.4):

* line / square / circle: lap fillets along one edge of / around a thin (5 mm) plate / disc lying
  on the table, torch 70 deg (20 deg off vertical, leaning outward). A T joint at 45 deg was the
  first idea for `line`; it needs a ~0.1 m higher table than the other two (reach_check). All-around seams with the 45 deg bisector are out of the
  Z1's reach from one stance: on the far side the torch has to point back at the robot, past the
  wrist's range, and a tall part hides the corner (reach_check, M2 2026-12-07). Near vertical, the
  torch orientation barely changes around the seam and the rest is roll, which is free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

Vec = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # (w, x, y, z)

# Table (a box under W). Its near edge is TABLE_NEAR_EDGE in front of the workpiece center, so the
# robot can get close to the workpiece without its legs hitting the table.
TABLE_SIZE: Vec = (0.40, 0.60, 0.0)  # x, y; z (height) is set by the caller
TABLE_NEAR_EDGE = 0.12
# Table top above the ground: plates on the floor, welded crouched (§6). 0.40 standing (M2-M4).
TABLE_HEIGHT = 0.05
WORK_ANGLE_DEG = 45.0


# --- small vector / quaternion helpers -----------------------------------------------------------
def add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a: Vec, s: float) -> Vec:
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a: Vec) -> float:
    return math.sqrt(dot(a, a))


def unit(a: Vec) -> Vec:
    return scale(a, 1.0 / norm(a))


def quat_from_axes(x: Vec, y: Vec, z: Vec) -> Quat:
    """Quaternion (w, x, y, z) of the rotation whose columns are the given orthonormal axes."""
    m00, m10, m20 = x
    m01, m11, m21 = y
    m02, m12, m22 = z
    tr = m00 + m11 + m22
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        return (0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    if m00 > m11 and m00 > m22:
        s = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
        return ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    if m11 > m22:
        s = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
        return ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    s = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
    return ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)


def quat_mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_rotate(q: Quat, v: Vec) -> Vec:
    w, x, y, z = q
    u = (x, y, z)
    t = scale(cross(u, v), 2.0)
    return add(add(v, scale(t, w)), cross(u, t))


def quat_from_yaw(yaw: float) -> Quat:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


@dataclass
class Pose:
    p: Vec
    q: Quat = (1.0, 0.0, 0.0, 0.0)

    def compose(self, other: "Pose") -> "Pose":
        """self * other (other expressed in self's frame)."""
        return Pose(add(self.p, quat_rotate(self.q, other.p)), quat_mul(self.q, other.q))

    def axis(self, i: int) -> Vec:
        return quat_rotate(self.q, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))[i])

    def inverse(self) -> "Pose":
        w, x, y, z = self.q
        qi = (w, -x, -y, -z)
        return Pose(scale(quat_rotate(qi, self.p), -1.0), qi)


# --- shapes ---------------------------------------------------------------------------------------
@dataclass
class Box:
    name: str
    size: Vec
    pose: Pose  # center, in W


@dataclass
class Cylinder:
    name: str
    radius: float
    height: float
    pose: Pose  # center, axis = local z, in W


@dataclass
class Segment:
    kind: str  # "LIN" | "CIRC"
    goal: Pose  # TCP pose at the end of the segment, in W
    center: Vec | None = None  # CIRC only, in W


@dataclass
class Workpiece:
    kind: str
    parts: list = field(default_factory=list)  # Box | Cylinder, in W (table not included)
    start: Pose | None = None  # TCP pose where the bead starts, in W
    segments: list[Segment] = field(default_factory=list)
    path: list[Vec] = field(default_factory=list)  # the ideal seam, densely sampled, in W (metrics)
    poses: list[Pose] = field(default_factory=list)  # TCP poses every ~1 cm along the seam (reachability)


def torch_pose(point: Vec, normal: Vec, travel: Vec, work_angle_deg: float = WORK_ANGLE_DEG) -> Pose:
    """TCP pose on a fillet seam at `point` between a face (outward `normal`, horizontal) and the
    surface below (+z). The torch comes from above the face side, `work_angle` above the lower
    surface, and points into the corner."""
    a = math.radians(work_angle_deg)
    # Direction from the corner back up the torch: out along the face normal and up.
    back = add(scale(unit(normal), math.cos(a)), (0.0, 0.0, math.sin(a)))
    z = scale(back, -1.0)
    x = unit(sub(travel, scale(z, dot(travel, z))))
    y = cross(z, x)
    return Pose(point, quat_from_axes(x, y, z))


def with_roll(p: Pose, roll: float) -> Pose:
    """The same TCP pose rotated about its own z (torch axis). The torch is round, so the roll is a
    free choice; pick it to keep the wrist inside its range."""
    return Pose(p.p, quat_mul(p.q, (math.cos(roll / 2), 0.0, 0.0, math.sin(roll / 2))))


FLOOR_MARGIN = 0.02  # m below the ground, clear of the feet and a slightly tilted trunk


def floor_box(height: float) -> Box:
    """The ground around the table and robot, for planning only (Isaac has its own)."""
    return Box("floor", (2.4, 2.4, 0.01), Pose((-0.3, 0.0, -height - FLOOR_MARGIN - 0.005)))


def table_box(height: float) -> Box:
    """The table under W: top at W z = 0, near (robot-side) edge TABLE_NEAR_EDGE in front of W."""
    lx, ly, _ = TABLE_SIZE
    return Box("table", (lx, ly, height), Pose((lx / 2 - TABLE_NEAR_EDGE, 0.0, -height / 2)))


def _sample_line(a: Vec, b: Vec, step: float) -> list[Vec]:
    n = max(1, int(math.ceil(norm(sub(b, a)) / step)))
    return [add(a, scale(sub(b, a), i / n)) for i in range(n + 1)]


LAP_THICK = 0.005
LAP_WORK_ANGLE = 70.0


def make_line(length: float = 0.24) -> Workpiece:
    """A thin rectangular plate on the table; lap fillet along its robot-side edge."""
    thick, ang = LAP_THICK, LAP_WORK_ANGLE
    width = 0.12
    wp = Workpiece("line")
    wp.parts.append(Box("plate", (width, length + 0.04, thick), Pose((width / 2, 0.0, thick / 2))))
    n = (-1.0, 0.0, 0.0)  # the plate edge toward the robot, at W x = 0
    a = (0.0, length / 2, 0.0)
    b = (0.0, -length / 2, 0.0)
    travel = unit(sub(b, a))
    wp.start = torch_pose(a, n, travel, ang)
    wp.segments = [Segment("LIN", torch_pose(b, n, travel, ang))]
    wp.path = _sample_line(a, b, 0.001)
    wp.poses = [torch_pose(p, n, travel, ang) for p in _sample_line(a, b, 0.01)]
    return wp


def make_square(side: float = 0.12) -> Workpiece:
    """A thin square plate on the table; lap fillet all around it, counter-clockwise seen from
    above, starting at the robot-side left corner. At each corner the torch turns in place (LIN
    with rotation only) to the next side's orientation."""
    thick, ang = LAP_THICK, LAP_WORK_ANGLE
    h = side / 2
    wp = Workpiece("square")
    wp.parts.append(Box("plate", (side, side, thick), Pose((0.0, 0.0, thick / 2))))
    corners = [(-h, h, 0.0), (-h, -h, 0.0), (h, -h, 0.0), (h, h, 0.0)]
    corners.append(corners[0])
    sides = []
    for a, b in zip(corners[:-1], corners[1:]):
        travel = unit(sub(b, a))
        normal = cross(travel, (0.0, 0.0, 1.0))  # CCW from above: outward = travel x up
        sides.append((a, b, normal, travel))
    wp.start = torch_pose(sides[0][0], sides[0][2], sides[0][3], ang)
    for i, (a, b, n, t) in enumerate(sides):
        if i > 0:  # turn in place at the corner
            wp.segments.append(Segment("LIN", torch_pose(a, n, t, ang)))
            n0, t0 = sides[i - 1][2], sides[i - 1][3]
            for k in range(1, 6):  # the turn, for reachability sampling
                f = k / 6
                wp.poses.append(torch_pose(a, unit(add(scale(n0, 1 - f), scale(n, f))),
                                           unit(add(scale(t0, 1 - f), scale(t, f))), ang))
        wp.segments.append(Segment("LIN", torch_pose(b, n, t, ang)))
        wp.path += _sample_line(a, b, 0.001)
        wp.poses += [torch_pose(p, n, t, ang) for p in _sample_line(a, b, 0.01)]
    return wp


def make_circle(radius: float = 0.05) -> Workpiece:
    """A thin disc on the table; lap fillet around it as 4 quarter arcs (one CIRC cannot do
    360 deg), counter-clockwise from above, starting on the robot side."""
    height = LAP_THICK
    wp = Workpiece("circle")
    wp.parts.append(Cylinder("disc", radius, height, Pose((0.0, 0.0, height / 2))))
    c = (0.0, 0.0, 0.0)

    def at(th: float) -> Pose:
        p = (radius * math.cos(th), radius * math.sin(th), 0.0)
        n = (math.cos(th), math.sin(th), 0.0)
        t = (-math.sin(th), math.cos(th), 0.0)
        return torch_pose(p, n, t, LAP_WORK_ANGLE)

    th0 = math.pi  # robot side
    wp.start = at(th0)
    for k in range(1, 5):
        wp.segments.append(Segment("CIRC", at(th0 + k * math.pi / 2), center=c))
    k = max(8, int(2 * math.pi * radius / 0.01))
    wp.poses = [at(th0 + 2 * math.pi * i / k) for i in range(k + 1)]
    n = 720
    wp.path = [(radius * math.cos(th0 + 2 * math.pi * i / n), radius * math.sin(th0 + 2 * math.pi * i / n), 0.0)
               for i in range(n + 1)]
    return wp


MAKERS = {"line": make_line, "square": make_square, "circle": make_circle}


def make(kind: str) -> Workpiece:
    return MAKERS[kind]()


def offset_to_path(p: Vec, path: list[Vec]) -> Vec:
    """p minus its nearest point on a densely sampled polyline."""
    best, off = float("inf"), (0.0, 0.0, 0.0)
    for a, b in zip(path[:-1], path[1:]):
        ab = sub(b, a)
        L2 = dot(ab, ab)
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, dot(sub(p, a), ab) / L2))
        o = sub(p, add(a, scale(ab, t)))
        if norm(o) < best:
            best, off = norm(o), o
    return off
