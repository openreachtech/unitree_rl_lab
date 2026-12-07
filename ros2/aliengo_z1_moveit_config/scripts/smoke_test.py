#!/usr/bin/env python3
"""M0 smoke test of the arm stack (doc/design/arm_moveit.md §12): Pilz PTP / LIN / CIRC.

Run against `ros2 launch aliengo_z1_moveit_config arm.launch.py` (mock or isaac), with system
ROS 2 Humble sourced (not the Isaac venv):

    python3 ros2/aliengo_z1_moveit_config/scripts/smoke_test.py

Steps, each through the Pilz MoveGroupSequence action (/sequence_move_group, plan + execute):
  0. the SRDF states `folded` and `ready` are collision free (/check_state_validity)
  1. PTP to `ready` (joint goal)
  2. LIN: TCP 5 cm forward, orientation kept
  3. LIN + CIRC sequence: a full 6 cm diameter circle in the TCP's x-y plane as 4 quarter arcs
     (the seam shape `circle` of §5.2), blended into one trajectory
After each step the TCP pose from /compute_fk on the final joint state is compared to the goal and,
when Isaac runs (hardware:=isaac), so is the ground-truth TCP on /sim/tcp_pose.
"""

from __future__ import annotations

import math
import sys

import rclpy
from geometry_msgs.msg import Point, Pose, PoseStamped
from moveit_msgs.action import MoveGroupSequence
from moveit_msgs.msg import (
    BoundingVolume,
    Constraints,
    JointConstraint,
    MotionPlanRequest,
    MotionSequenceItem,
    MoveItErrorCodes,
    OrientationConstraint,
    PositionConstraint,
    RobotState,
)
from moveit_msgs.srv import GetPositionFK, GetStateValidity
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

GROUP = "arm"
FRAME = "base"
TCP = "tcp"
PIPELINE = "pilz_industrial_motion_planner"
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
STATES = {"folded": [0.0, 0.2, -0.2, 0.0, 0.0, 0.0], "ready": [0.0, 1.2, -1.0, -0.6, 0.0, 0.0]}
WELD_SCALING = 0.1  # 0.1 x max_trans_vel 0.1 m/s = 10 mm/s


def _err_name(code: int) -> str:
    for k, v in vars(MoveItErrorCodes).items():
        if k.isupper() and v == code:
            return k
    return str(code)


class Smoke(Node):
    def __init__(self) -> None:
        super().__init__("arm_smoke_test")
        self.seq = ActionClient(self, MoveGroupSequence, "/sequence_move_group")
        self.fk = self.create_client(GetPositionFK, "/compute_fk")
        self.valid = self.create_client(GetStateValidity, "/check_state_validity")
        self.js: JointState | None = None
        self.create_subscription(JointState, "/joint_states", self._js, 10)
        self.create_subscription(JointState, "/sim/joint_states", self._js, 10)
        self.gt_tcp: Pose | None = None
        self.create_subscription(PoseStamped, "/sim/tcp_pose", lambda m: setattr(self, "gt_tcp", m.pose), 10)

    def _js(self, msg: JointState) -> None:
        self.js = msg

    def _call(self, client, req):
        client.wait_for_service(timeout_sec=10.0)
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=10.0)
        return fut.result()

    # ---- helpers -------------------------------------------------------------------------------
    def full_state(self, arm: list[float] | None = None) -> RobotState:
        while self.js is None:
            rclpy.spin_once(self, timeout_sec=0.1)
        js = JointState(name=list(self.js.name), position=list(self.js.position))
        if arm is not None:
            for n, q in zip(ARM_JOINTS, arm):
                js.position[js.name.index(n)] = q
        return RobotState(joint_state=js)

    def tcp_pose(self) -> Pose:
        self.js = None
        req = GetPositionFK.Request(fk_link_names=[TCP], robot_state=self.full_state())
        req.header.frame_id = FRAME
        return self._call(self.fk, req).pose_stamped[0].pose

    def check_valid(self, name: str) -> bool:
        req = GetStateValidity.Request(robot_state=self.full_state(STATES[name]), group_name=GROUP)
        res = self._call(self.valid, req)
        for c in res.contacts:
            self.get_logger().error(f"  {name}: contact {c.contact_body_1} <-> {c.contact_body_2}")
        return res.valid

    @staticmethod
    def _req(planner: str, scaling: float) -> MotionPlanRequest:
        r = MotionPlanRequest(group_name=GROUP, pipeline_id=PIPELINE, planner_id=planner)
        r.max_velocity_scaling_factor = scaling
        r.max_acceleration_scaling_factor = scaling
        r.allowed_planning_time = 5.0
        return r

    def joint_item(self, q: list[float], scaling: float = 0.3) -> MotionSequenceItem:
        r = self._req("PTP", scaling)
        r.goal_constraints = [
            Constraints(joint_constraints=[
                JointConstraint(joint_name=n, position=v, tolerance_above=1e-3, tolerance_below=1e-3, weight=1.0)
                for n, v in zip(ARM_JOINTS, q)
            ])
        ]
        return MotionSequenceItem(req=r)

    @staticmethod
    def _pos_constraint(p: Point, name: str = "", radius: float = 1e-4) -> Constraints:
        pc = PositionConstraint(link_name=TCP, weight=1.0)
        pc.header.frame_id = FRAME
        pc.constraint_region = BoundingVolume(
            primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[radius])],
            primitive_poses=[Pose(position=p)],
        )
        return Constraints(name=name, position_constraints=[pc])

    def pose_item(self, planner: str, goal: Pose, scaling: float, center: Point | None = None,
                  blend: float = 0.0) -> MotionSequenceItem:
        r = self._req(planner, scaling)
        c = self._pos_constraint(goal.position)
        oc = OrientationConstraint(link_name=TCP, orientation=goal.orientation, weight=1.0,
                                   absolute_x_axis_tolerance=1e-3, absolute_y_axis_tolerance=1e-3,
                                   absolute_z_axis_tolerance=1e-3)
        oc.header.frame_id = FRAME
        c.orientation_constraints = [oc]
        r.goal_constraints = [c]
        if center is not None:
            # CIRC auxiliary point. Pilz reads only the position; the region is huge because
            # Humble's move_group also checks every planned state against path_constraints
            # (planning_pipeline.cpp check_solution_paths) and a tiny sphere fails them all.
            r.path_constraints = self._pos_constraint(center, name="center", radius=10.0)
        return MotionSequenceItem(req=r, blend_radius=blend)

    def run(self, label: str, items: list[MotionSequenceItem], goal: Pose | None = None) -> bool:
        goal_msg = MoveGroupSequence.Goal()
        goal_msg.request.items = items
        goal_msg.planning_options.planning_scene_diff.is_diff = True
        goal_msg.planning_options.planning_scene_diff.robot_state.is_diff = True
        self.seq.wait_for_server(timeout_sec=10.0)
        fut = self.seq.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, fut)
        res_fut = fut.result().get_result_async()
        rclpy.spin_until_future_complete(self, res_fut, timeout_sec=120.0)
        res = res_fut.result().result.response
        code = res.error_code.val
        n_pts = sum(len(t.joint_trajectory.points) for t in res.planned_trajectories)
        ok = code == MoveItErrorCodes.SUCCESS
        msg = f"{label}: {_err_name(code)}, {n_pts} points, planning {res.planning_time:.2f} s"
        if ok and goal is not None:
            # Let the controller settle and the joint state catch up, then measure.
            end = self.get_clock().now().nanoseconds + 1.5e9
            while self.get_clock().now().nanoseconds < end:
                rclpy.spin_once(self, timeout_sec=0.05)
            p = self.tcp_pose().position
            g = goal.position
            err = math.dist((p.x, p.y, p.z), (g.x, g.y, g.z))
            msg += f", final TCP error {err * 1000:.2f} mm"
            if self.gt_tcp is not None:
                q = self.gt_tcp.position
                msg += f" (Isaac GT {math.dist((q.x, q.y, q.z), (g.x, g.y, g.z)) * 1000:.2f} mm)"
        if ok:
            self.get_logger().info(msg)
        else:
            self.get_logger().error(msg)
        return ok


def main() -> int:
    rclpy.init()
    node = Smoke()
    log = node.get_logger()
    ok = True

    for name in STATES:
        v = node.check_valid(name)
        log.info(f"state {name}: {'valid' if v else 'IN COLLISION'}")
        ok &= v

    ok &= node.run("PTP -> ready", [node.joint_item(STATES["ready"])])
    start = node.tcp_pose()
    p = start.position
    log.info(f"TCP at ready: ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}) in {FRAME}")

    fwd = Pose(position=Point(x=p.x + 0.05, y=p.y, z=p.z), orientation=start.orientation)
    ok &= node.run("LIN +5 cm x", [node.pose_item("LIN", fwd, WELD_SCALING)], goal=fwd)

    # Circle of radius r around c in the base x-y plane at the current height: LIN to the first
    # point, then 4 CIRC quarters; blend 0 (Pilz forbids blending the last item; stops are fine).
    r = 0.03
    c = Point(x=fwd.position.x, y=fwd.position.y, z=fwd.position.z)
    pts = [Pose(position=Point(x=c.x + r * math.cos(a), y=c.y + r * math.sin(a), z=c.z),
                orientation=start.orientation) for a in (0, math.pi / 2, math.pi, 1.5 * math.pi, 2 * math.pi)]
    items = [node.pose_item("LIN", pts[0], WELD_SCALING)]
    items += [node.pose_item("CIRC", q, WELD_SCALING, center=c) for q in pts[1:]]
    ok &= node.run("LIN + 4x CIRC circle r=3 cm", items, goal=pts[-1])

    ok &= node.run("PTP -> folded", [node.joint_item(STATES["folded"])])
    log.info("ALL OK" if ok else "FAILED")
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
