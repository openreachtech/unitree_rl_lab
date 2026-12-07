from __future__ import annotations

import torch
from typing import TYPE_CHECKING

try:
    from isaaclab.utils.math import quat_apply_inverse
except ImportError:
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

"""
Joint penalties.
"""


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize the energy used by the robot's joints."""
    asset: Articulation = env.scene[asset_cfg.name]

    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def stand_still(
    env: ManagerBasedRLEnv, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]

    reward = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return reward * (cmd_norm < 0.1)


"""
Robot.
"""


def orientation_l2(
    env: ManagerBasedRLEnv, desired_gravity: list[float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward the agent for aligning its gravity with the desired gravity vector using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    desired_gravity = torch.tensor(desired_gravity, device=env.device)
    cos_dist = torch.sum(asset.data.projected_gravity_b * desired_gravity, dim=-1)  # cosine distance
    normalized = 0.5 * cos_dist + 0.5  # map from [-1, 1] to [0, 1]
    return torch.square(normalized)


def upward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize z-axis base linear velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.square(1 - asset.data.projected_gravity_b[:, 2])
    return reward


def joint_position_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, stand_still_scale: float, velocity_threshold: float
) -> torch.Tensor:
    """Penalize joint position error from default on the articulation."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command("base_velocity"), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    reward = torch.linalg.norm((asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    return torch.where(torch.logical_or(cmd > 0.0, body_vel > velocity_threshold), reward, stand_still_scale * reward)


"""
Feet rewards.
"""


def off_terrain(env: ManagerBasedRLEnv, func, params: dict, terrain_types: tuple[int, ...]) -> torch.Tensor:
    """``func(env, **params)``, but 0 (or False, for a termination) on the ``terrain_types`` columns.
    ``params`` is the wrapped term's own; its ``SceneEntityCfg``s are resolved here, on the first call."""
    for value in params.values():
        if isinstance(value, SceneEntityCfg) and not getattr(value, "_resolved_here", False):
            value.resolve(env.scene)
            value._resolved_here = True
    out = func(env, **params)
    on = torch.isin(env.scene.terrain.terrain_types, torch.tensor(terrain_types, device=env.device))
    return out & ~on if out.dtype == torch.bool else out * ~on


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    # Penalize feet hitting vertical surfaces
    reward = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    return reward


def stumbling(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, terrain_types: tuple[int, ...] | None = None
) -> torch.Tensor:
    """Number of bodies pushed sideways more than down: max |F_xy| > 1.1 max F_z + 1 N over the sensor
    history. Only on ``terrain_types`` (terrain columns) if given. He et al., "Humanoid Mobility via
    Attention-based Contacts", Table 3."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    forces_xy = torch.linalg.norm(forces[..., :2], dim=-1).max(dim=1)[0]
    forces_z = forces[..., 2].max(dim=1)[0]
    reward = (forces_xy > 1.1 * forces_z + 1.0).sum(dim=1).float()
    if terrain_types is not None:
        types = torch.tensor(terrain_types, device=env.device)
        reward *= torch.isin(env.scene.terrain.terrain_types, types).float()
    return reward


def feet_height_body(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    cur_footpos_translated = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_pos_w[:, :].unsqueeze(1)
    footpos_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    cur_footvel_translated = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :] - asset.data.root_lin_vel_w[
        :, :
    ].unsqueeze(1)
    footvel_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    for i in range(len(asset_cfg.body_ids)):
        footpos_in_body_frame[:, i, :] = quat_apply_inverse(asset.data.root_quat_w, cur_footpos_translated[:, i, :])
        footvel_in_body_frame[:, i, :] = quat_apply_inverse(asset.data.root_quat_w, cur_footvel_translated[:, i, :])
    foot_z_target_error = torch.square(footpos_in_body_frame[:, :, 2] - target_height).view(env.num_envs, -1)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(footvel_in_body_frame[:, :, :2], dim=2))
    reward = torch.sum(foot_z_target_error * foot_velocity_tanh, dim=1)
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def foot_clearance_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground.

    Without ``sensor_cfg`` the height is measured from z = 0 (flat terrain). With a
    ray-caster ``sensor_cfg`` it is measured from the terrain under each foot, taken
    as the hit height of the ray nearest to the foot in xy.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    ground_z = 0.0
    if sensor_cfg is not None:
        hits = env.scene.sensors[sensor_cfg.name].data.ray_hits_w  # (N, R, 3)
        d2 = (foot_pos[:, :, None, :2] - hits[:, None, :, :2]).square().sum(dim=-1)  # (N, F, R)
        nearest = d2.argmin(dim=-1)  # (N, F)
        ground_z = torch.gather(hits[..., 2], 1, nearest)
        ground_z = torch.nan_to_num(ground_z, nan=0.0, posinf=0.0, neginf=0.0)
    foot_z_target_error = torch.square(foot_pos[..., 2] - ground_z - target_height)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)


def feet_too_near(
    env: ManagerBasedRLEnv, threshold: float = 0.2, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


def feet_contact_without_cmd(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity"
) -> torch.Tensor:
    """
    Reward for feet contact when the command is zero.
    """
    # asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0

    command_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    reward = torch.sum(is_contact, dim=-1).float()
    return reward * (command_norm < 0.1)


def air_time_variance_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize variance in the amount of time each foot spends in the air/on the ground relative to each other"""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError("Activate ContactSensor's track_air_time!")
    # compute the reward
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    return torch.var(torch.clip(last_air_time, max=0.5), dim=1) + torch.var(
        torch.clip(last_contact_time, max=0.5), dim=1
    )


"""
Feet Gait rewards.
"""


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name=None,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    phases = []
    for offset_ in offset:
        phase = (global_phase + offset_) % 1.0
        phases.append(phase)
    leg_phase = torch.cat(phases, dim=-1)

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(len(sensor_cfg.body_ids)):
        is_stance = leg_phase[:, i] < threshold
        reward += ~(is_stance ^ is_contact[:, i])

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > 0.1
    return reward


"""
Other rewards.
"""


def joint_mirror(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "joint_mirror_joints_cache") or env.joint_mirror_joints_cache is None:
        # Cache joint positions for all pairs
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair] for joint_pair in mirror_joints
        ]
    reward = torch.zeros(env.num_envs, device=env.device)
    # Iterate over all joint pairs
    for joint_pair in env.joint_mirror_joints_cache:
        # Calculate the difference for each pair and add to the total reward
        reward += torch.sum(
            torch.square(asset.data.joint_pos[:, joint_pair[0][0]] - asset.data.joint_pos[:, joint_pair[1][0]]),
            dim=-1,
        )
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    return reward


def terrain_height_under(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    """(ground z, any hit) per env: mean hit height of a ray caster, leaving out rays that
    missed the mesh (inf hits, e.g. off the terrain edge). ground z is 0 where no ray hit."""
    hit_z = env.scene.sensors[sensor_cfg.name].data.ray_hits_w[..., 2]
    valid = torch.isfinite(hit_z)
    n_valid = valid.sum(dim=1)
    ground_z = torch.where(valid, hit_z, 0.0).sum(dim=1) / n_valid.clamp(min=1)
    return ground_z, n_valid > 0


def base_height_terrain_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Squared error of base height above the terrain under the ray caster.

    Like ``isaaclab.envs.mdp.base_height_l2`` with a sensor, but never inf/NaN: missed
    rays are left out, and an env with no hit at all gets no penalty.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    ground_z, has_hit = terrain_height_under(env, sensor_cfg)
    err = torch.square(asset.data.root_pos_w[:, 2] - ground_z - target_height)
    return torch.where(has_hit, err, 0.0)


def root_height_below_minimum_terrain(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Termination: base below ``minimum_height`` above the terrain under the ray caster.

    ``isaaclab.envs.mdp.root_height_below_minimum`` measures from z = 0, which on terrain
    sunk below 0 (the bottom of an inverted pyramid) ends episodes of a standing robot.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    ground_z, has_hit = terrain_height_under(env, sensor_cfg)
    return has_hit & (asset.data.root_pos_w[:, 2] - ground_z < minimum_height)


def foot_clearance_local_max_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfgs: list[SceneEntityCfg],
    target_height: float,
    std: float,
    tanh_mult: float,
    radius: float = 0.1,
) -> torch.Tensor:
    """``foot_clearance_reward`` with the ground under each foot taken as the *highest* hit of
    that foot's own ray grid within ``radius`` of the foot in xy.

    The nearest-ray ground of ``foot_clearance_reward`` drops to the bottom of a gap or a hole
    between stepping stones, which pays a foot for "clearance" it never lifted. The local max
    reads the surface the foot is actually over (a stone's edge, the lip of a step).
    ``sensor_cfgs`` is one ray caster per foot, in ``asset_cfg.body_ids`` order.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    ground = []
    for i, cfg in enumerate(sensor_cfgs):
        hits = env.scene.sensors[cfg.name].data.ray_hits_w  # (N, R, 3)
        d2 = (hits[..., :2] - foot_pos[:, i : i + 1, :2]).square().sum(dim=-1)
        z = torch.where((d2 <= radius**2) & torch.isfinite(hits[..., 2]), hits[..., 2], -torch.inf)
        g = z.max(dim=1).values
        ground.append(torch.where(torch.isfinite(g), g, foot_pos[:, i, 2]))  # nothing near: no clearance term
    ground_z = torch.stack(ground, dim=1)
    err = torch.square(foot_pos[..., 2] - ground_z - target_height)
    vel = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    return torch.exp(-torch.sum(err * vel, dim=1) / std)
