"""Thin MoveIt 2 client for the welding demo (doc/design/arm_moveit.md §3.0 (b), §9).

What it talks to (all served by move_group, see aliengo_z1_moveit_config/launch/arm.launch.py):
  /apply_planning_scene  ApplyPlanningScene   add/remove the table and workpiece boxes/cylinders
  /compute_ik            GetPositionIK        reachability checks
  /compute_fk            GetPositionFK        TCP of a joint state
  /sequence_move_group   MoveGroupSequence    Pilz PTP / LIN / CIRC items, planned and executed
"""

from __future__ import annotations

from moveit_msgs.action import MoveGroupSequence
from moveit_msgs.msg import (
    BoundingVolume,
    CollisionObject,
    Constraints,
    JointConstraint,
    MotionPlanRequest,
    MotionSequenceItem,
    MoveItErrorCodes,
    OrientationConstraint,
    PlanningScene,
    PositionConstraint,
    RobotState,
)
from moveit_msgs.srv import ApplyPlanningScene, GetPositionFK, GetPositionIK
from geometry_msgs.msg import Point, Pose as PoseMsg, PoseStamped, Quaternion
from rclpy.action import ActionClient
from rclpy.node import Node
import rclpy
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

from . import workpieces as wpc

GROUP = "arm"
FRAME = "base"
TCP = "tcp"
PIPELINE = "pilz_industrial_motion_planner"
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
FOLDED = [0.0, 0.2, -0.2, 0.0, 0.0, 0.0]
READY = [0.0, 1.2, -1.0, -0.6, 0.0, 0.0]


def error_name(code: int) -> str:
    for k, v in vars(MoveItErrorCodes).items():
        if k.isupper() and v == code:
            return k
    return str(code)


def to_msg(p: wpc.Pose) -> PoseMsg:
    w, x, y, z = p.q
    return PoseMsg(position=Point(x=p.p[0], y=p.p[1], z=p.p[2]), orientation=Quaternion(w=w, x=x, y=y, z=z))


def from_msg(m: PoseMsg) -> wpc.Pose:
    o = m.orientation
    return wpc.Pose((m.position.x, m.position.y, m.position.z), (o.w, o.x, o.y, o.z))


class MoveItClient:
    def __init__(self, node: Node):
        self.node = node
        self.seq = ActionClient(node, MoveGroupSequence, "/sequence_move_group")
        self.scene_srv = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.ik_srv = node.create_client(GetPositionIK, "/compute_ik")
        self.fk_srv = node.create_client(GetPositionFK, "/compute_fk")
        self.objects: set[str] = set()  # ids this client put into the scene

    # ---- services ----------------------------------------------------------------------------
    def _call(self, client, req, timeout: float = 10.0):
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"service {client.srv_name} not available")
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout)
        return fut.result()

    def clear_world(self) -> bool:
        """Remove every collision object in the planning scene, also ones other processes added
        (each weld_once run is a new client; its `plate` / `disc` would otherwise stay)."""
        from moveit_msgs.msg import PlanningSceneComponents
        from moveit_msgs.srv import GetPlanningScene

        srv = self.node.create_client(GetPlanningScene, "/get_planning_scene")
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        res = self._call(srv, req)
        self.node.destroy_client(srv)
        names = [o.id for o in res.scene.world.collision_objects]
        self.objects = set()
        if not names:
            return True
        objs = []
        for name in names:
            o = CollisionObject(id=name, operation=CollisionObject.REMOVE)
            o.header.frame_id = FRAME
            objs.append(o)
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = objs
        scene.robot_state.is_diff = True
        return self._call(self.scene_srv, ApplyPlanningScene.Request(scene=scene)).success

    def set_objects(self, shapes: list, frame_pose: wpc.Pose) -> bool:
        """Make these Box/Cylinder shapes (defined in a frame whose pose in `base` is frame_pose)
        the world of the planning scene: earlier ones from this client are removed first. (Removing
        an id the scene does not have fails the whole diff.)"""
        objs = []
        for name in self.objects - {s.name for s in shapes}:
            o = CollisionObject(id=name, operation=CollisionObject.REMOVE)
            o.header.frame_id = FRAME
            objs.append(o)
        for s in shapes:
            o = CollisionObject(id=s.name, operation=CollisionObject.ADD)
            o.header.frame_id = FRAME
            if isinstance(s, wpc.Box):
                prim = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(s.size))
            else:
                prim = SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[s.height, s.radius])
            o.primitives = [prim]
            o.primitive_poses = [to_msg(frame_pose.compose(s.pose))]
            objs.append(o)
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = objs
        scene.robot_state.is_diff = True
        ok = self._call(self.scene_srv, ApplyPlanningScene.Request(scene=scene)).success
        if ok:
            self.objects = {s.name for s in shapes}
        return ok

    def ik(self, pose: wpc.Pose, seed: JointState | None = None, avoid_collisions: bool = True,
           timeout: float = 0.2) -> list[float] | None:
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = GROUP
        r.ik_link_name = TCP
        r.avoid_collisions = avoid_collisions
        r.pose_stamped = PoseStamped(pose=to_msg(pose))
        r.pose_stamped.header.frame_id = FRAME
        r.timeout.sec, r.timeout.nanosec = int(timeout), int((timeout % 1) * 1e9)
        if seed is not None:
            r.robot_state = RobotState(joint_state=seed)
        r.robot_state.is_diff = True
        res = self._call(self.ik_srv, req)
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            return None
        js = res.solution.joint_state
        return [js.position[js.name.index(n)] for n in ARM_JOINTS]

    # ---- motion requests ---------------------------------------------------------------------
    @staticmethod
    def _req(planner: str, scaling: float) -> MotionPlanRequest:
        r = MotionPlanRequest(group_name=GROUP, pipeline_id=PIPELINE, planner_id=planner)
        r.max_velocity_scaling_factor = scaling
        r.max_acceleration_scaling_factor = scaling
        r.allowed_planning_time = 10.0
        return r

    @staticmethod
    def joint_item(q: list[float], scaling: float = 0.3, planner: str = "PTP") -> MotionSequenceItem:
        """PTP (or LIN: Cartesian straight line to the pose of these joints) to a joint goal."""
        r = MoveItClient._req(planner, scaling)
        r.goal_constraints = [
            Constraints(joint_constraints=[
                JointConstraint(joint_name=n, position=v, tolerance_above=1e-3, tolerance_below=1e-3, weight=1.0)
                for n, v in zip(ARM_JOINTS, q)
            ])
        ]
        return MotionSequenceItem(req=r)

    @staticmethod
    def _position(p: wpc.Vec, name: str = "", radius: float = 1e-4) -> Constraints:
        pc = PositionConstraint(link_name=TCP, weight=1.0)
        pc.header.frame_id = FRAME
        pc.constraint_region = BoundingVolume(
            primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[radius])],
            primitive_poses=[PoseMsg(position=Point(x=p[0], y=p[1], z=p[2]))],
        )
        return Constraints(name=name, position_constraints=[pc])

    @staticmethod
    def pose_item(planner: str, goal: wpc.Pose, scaling: float, center: wpc.Vec | None = None,
                  blend: float = 0.0) -> MotionSequenceItem:
        """PTP / LIN / CIRC to a TCP pose in `base`."""
        r = MoveItClient._req(planner, scaling)
        c = MoveItClient._position(goal.p)
        oc = OrientationConstraint(link_name=TCP, orientation=to_msg(goal).orientation, weight=1.0,
                                   absolute_x_axis_tolerance=1e-3, absolute_y_axis_tolerance=1e-3,
                                   absolute_z_axis_tolerance=1e-3)
        oc.header.frame_id = FRAME
        c.orientation_constraints = [oc]
        r.goal_constraints = [c]
        if center is not None:
            # CIRC auxiliary point. Pilz reads only its position; the sphere is huge because Humble's
            # move_group also checks every planned state against path_constraints (§5.2 note).
            r.path_constraints = MoveItClient._position(center, name="center", radius=10.0)
        return MotionSequenceItem(req=r, blend_radius=blend)

    def run(self, items: list[MotionSequenceItem], timeout: float = 300.0) -> tuple[int, float]:
        """Plan and execute a sequence. Returns (MoveItErrorCodes value, trajectory duration s)."""
        goal = MoveGroupSequence.Goal()
        goal.request.items = items
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        if not self.seq.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("/sequence_move_group not available")
        fut = self.seq.send_goal_async(goal)
        rclpy.spin_until_future_complete(self.node, fut)
        res_fut = fut.result().get_result_async()
        rclpy.spin_until_future_complete(self.node, res_fut, timeout_sec=timeout)
        res = res_fut.result().result.response
        dur = 0.0
        for t in res.planned_trajectories:
            pts = t.joint_trajectory.points
            if pts:
                dur += pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9
        return res.error_code.val, dur
