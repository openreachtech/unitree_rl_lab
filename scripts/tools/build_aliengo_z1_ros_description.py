"""Make the ROS 2 (RViz / MoveIt) flavor of the Aliengo + Z1 URDF for the welding demo.

Input is the merged URDF made by ``build_quadruped_z1_urdf.py`` (the one Isaac Lab spawns).
Output is ``ros2/aliengo_z1_description/urdf/generated/aliengo_z1_weld_body.urdf``, which the
hand-written ``aliengo_z1_weld.urdf.xacro`` of that package includes. Changes:

* The Unitree gripper (``gripperStator`` / ``gripperMover`` / ``jointGripper``) is removed and a
  straight welding torch is bolted to the ``link06`` flange instead (doc/design/arm_moveit.md
  §5.4): ``torch`` (cylinder r 15 mm, 0.20 m, 0.5 kg) and ``tcp`` at its tip + 15 mm wire
  stick-out. ``tcp`` z points along the torch, out of the nozzle.
* A ``lidar`` link for the MID-360, mounted like Go2's L1: at the trunk nose, pitched 2.8782 rad
  (``GO2_L1_ROT``). Position is provisional (§7).
* Mesh filenames become absolute ``file://`` URIs into the model directory, so the ~40 MB of
  meshes stay out of git. ``dont_collapse`` (an Isaac Sim extension attribute) is dropped.

    python scripts/tools/build_aliengo_z1_ros_description.py
"""

from __future__ import annotations

import argparse
import os
import xml.etree.ElementTree as ET

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_SRC = "~/unitree/unitree_model_ort/AliengoZ1/urdf/aliengo_z1.urdf"
DEFAULT_OUT = os.path.join(
    REPO_ROOT, "ros2", "aliengo_z1_description", "urdf", "generated", "aliengo_z1_weld_body.urdf"
)

GRIPPER_LINKS = {"gripperStator", "gripperMover"}
GRIPPER_JOINTS = {"gripperStator", "jointGripper"}

# Torch: straight, mounted where the gripper stator was (0.051 m along link06 +x, the flange axis).
FLANGE_X = 0.051
TORCH_LENGTH = 0.20
TORCH_RADIUS = 0.015
TORCH_MASS = 0.5
STICK_OUT = 0.015

# MID-360 mount, Go2-style (velocity_env_cfg_mid360.py GO2_L1_MOUNT / GO2_L1_ROT), moved to the
# front of Aliengo's longer trunk (0.647 m). Provisional.
LIDAR_XYZ = (0.35, 0.0, -0.03)
LIDAR_PITCH = 2.8782


def _fmt(*v: float) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def _sub(parent: ET.Element, tag: str, **attrib: str) -> ET.Element:
    return ET.SubElement(parent, tag, attrib)


def _fixed_joint(robot: ET.Element, name: str, parent: str, child: str, xyz, rpy=(0.0, 0.0, 0.0)) -> None:
    j = _sub(robot, "joint", name=name, type="fixed")
    _sub(j, "origin", xyz=_fmt(*xyz), rpy=_fmt(*rpy))
    _sub(j, "parent", link=parent)
    _sub(j, "child", link=child)


def _cylinder_x(parent: ET.Element, tag: str, length: float, radius: float) -> None:
    """A cylinder along +x starting at the link origin (URDF cylinders are along z, centered)."""
    e = _sub(parent, tag)
    _sub(e, "origin", xyz=_fmt(length / 2, 0, 0), rpy=_fmt(0, 1.5707963, 0))
    g = _sub(e, "geometry")
    _sub(g, "cylinder", length=_fmt(length), radius=_fmt(radius))


def add_torch(robot: ET.Element) -> None:
    link = _sub(robot, "link", name="torch")
    _cylinder_x(link, "visual", TORCH_LENGTH, TORCH_RADIUS)
    _cylinder_x(link, "collision", TORCH_LENGTH, TORCH_RADIUS)
    inertial = _sub(link, "inertial")
    _sub(inertial, "origin", xyz=_fmt(TORCH_LENGTH / 2, 0, 0), rpy="0 0 0")
    _sub(inertial, "mass", value=_fmt(TORCH_MASS))
    # Solid cylinder along x.
    ixx = 0.5 * TORCH_MASS * TORCH_RADIUS**2
    iyy = TORCH_MASS * (3 * TORCH_RADIUS**2 + TORCH_LENGTH**2) / 12
    _sub(inertial, "inertia", ixx=_fmt(ixx), iyy=_fmt(iyy), izz=_fmt(iyy), ixy="0", ixz="0", iyz="0")
    _fixed_joint(robot, "torch_joint", "link06", "torch", (FLANGE_X, 0, 0))

    _sub(robot, "link", name="tcp")
    # Rotate so tcp z = torch axis (+x of link06).
    _fixed_joint(robot, "tcp_joint", "torch", "tcp", (TORCH_LENGTH + STICK_OUT, 0, 0), (0, 1.5707963, 0))


def add_lidar(robot: ET.Element) -> None:
    _sub(robot, "link", name="lidar")
    _fixed_joint(robot, "lidar_joint", "base", "lidar", LIDAR_XYZ, (0, LIDAR_PITCH, 0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default=DEFAULT_SRC, help="Merged Aliengo+Z1 URDF (Isaac Lab's).")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    src = os.path.abspath(os.path.expanduser(args.src))
    src_dir = os.path.dirname(src)
    tree = ET.parse(src)
    robot = tree.getroot()

    for child in list(robot):
        if child.tag == "link" and child.get("name") in GRIPPER_LINKS:
            robot.remove(child)
        elif child.tag == "joint" and child.get("name") in GRIPPER_JOINTS:
            robot.remove(child)
        elif child.tag in ("transmission", "gazebo"):
            robot.remove(child)

    for joint in robot.iter("joint"):
        joint.attrib.pop("dont_collapse", None)
    for mesh in robot.iter("mesh"):
        fn = mesh.get("filename")
        if fn and "://" not in fn:
            mesh.set("filename", "file://" + os.path.normpath(os.path.join(src_dir, fn)))

    add_torch(robot)
    add_lidar(robot)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(args.out, encoding="unicode", xml_declaration=False)
    print(f"[INFO] wrote {args.out}")


if __name__ == "__main__":
    main()
