"""Flat-ground wheel-legged task configuration.

The task is model-agnostic: the concrete robot is injected by
``WheelLeggedFlatEnv`` from a versioned manifest in ``assets/robots``.
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from agent_world.robots import RobotProfile


def build_articulation_cfg(profile: RobotProfile) -> ArticulationCfg:
    """Create the Isaac Lab articulation config for one profile."""
    hip = profile.hip_actuator
    wheel = profile.wheel_actuator
    cfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(profile.usd_path),
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=1.0,
                linear_damping=0.0,
                angular_damping=0.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=False,
                enabled_self_collisions=False,
                solver_position_iteration_count=12,
                solver_velocity_iteration_count=6,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, profile.initial_base_height),
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        actuators={
            "hips": IdealPDActuatorCfg(
                joint_names_expr=list(profile.hip_joint_names),
                stiffness=hip.stiffness,
                damping=hip.damping,
                effort_limit=hip.effort_limit,
                velocity_limit=hip.velocity_limit,
                armature=hip.armature,
            ),
            "wheels": IdealPDActuatorCfg(
                joint_names_expr=list(profile.wheel_joint_names),
                stiffness=wheel.stiffness,
                damping=wheel.damping,
                effort_limit=wheel.effort_limit,
                velocity_limit=wheel.velocity_limit,
                armature=wheel.armature,
            ),
        },
    )
    if profile.spring is not None:
        # Passive gas springs still need an actuator entry so Isaac Lab writes
        # the effort target to PhysX.  They are not part of the action vector:
        # the environment sets their targets from the manifest every step.
        spring = profile.spring
        cfg.actuators["spring"] = IdealPDActuatorCfg(
            joint_names_expr=list(spring.joints),
            stiffness=spring.actuator.stiffness,
            damping=spring.actuator.damping,
            effort_limit=spring.actuator.effort_limit,
            velocity_limit=spring.actuator.velocity_limit,
            armature=spring.actuator.armature,
        )
    return cfg


@configclass
class WheelLeggedFlatEnvCfg(DirectRLEnvCfg):
    """Common task configuration for all supported wheel-legged profiles."""

    # Deliberately left to the env so the config class itself can be reused by
    # every profile while the user-visible configuration remains YAML-driven.
    decimation = 4
    episode_length_s = 20.0
    action_space = 6
    observation_space = 25
    state_space = 0
    # PPO collects num_steps_per_env env steps per runner iteration.  The
    # command curriculum is expressed in env steps, so resumes need this
    # anchor to keep the curriculum where it left off.
    training_progress_steps_per_iteration = 24

    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=4)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1024,
        env_spacing=2.0,
        replicate_physics=True,
        clone_in_fabric=False,
    )

    robot_cfg: ArticulationCfg | None = None
    profile_id: str = ""
    model_fingerprint: str = ""

    # override command amplitude during Play / demos; None follows the curriculum
    command_scale_override: float | None = None
    # Playback-only: hold the two wheel joints at their reset angle.  The
    # learned policy is unchanged; wheel actions are ignored while the hip
    # policy continues to run.
    lock_wheels: bool = False

    # rewards (dimensionless values added every control step)
    rew_alive: float = 1.0
    rew_track_vx: float = 1.5
    rew_track_wz: float = 1.0
    rew_upright: float = 0.5
    rew_height: float = 0.5
    rew_action_rate: float = -0.01
    rew_torque: float = -0.0005
    rew_terminated: float = -20.0
    upright_scale: float = 6.0
    height_sigma: float = 0.02

    # SCUT-inspired standing/movement training knobs.  They are neutral by
    # default (V1 training and all Play tasks); V2 fine-tuning enables them
    # in WheelLeggedFlatFineTuneEnvCfg below.
    standing_fraction: float = 0.0
    standstill_command_threshold: float = 0.1
    rew_stand_lin: float = 0.0
    rew_stand_wz: float = 0.0
    rew_yaw_hold: float = 0.0
    rew_stand_xy_pose: float = 0.0
    rew_track_vx_square: float = 0.0
    rew_track_wz_square: float = 0.0
    # Gait-quality terms: penalize residual base lateral/vertical speed and
    # roll/pitch rates so fine-tuning does not buy speed with body rocking.
    rew_base_lin_zy: float = 0.0
    rew_base_ang_xy: float = 0.0
    command_resample_time_range: tuple[float, float] | None = None


@configclass
class WheelLeggedFlatPlayEnvCfg(WheelLeggedFlatEnvCfg):
    """Playback configuration: full-size commands, no amplitude ramp."""

    command_scale_override: float | None = 1.0


@configclass
class WheelLeggedFlatFineTuneEnvCfg(WheelLeggedFlatEnvCfg):
    """SCUT-inspired fine-tuning configuration for the current V2 policy.

    A fifth of the command resamples are zero (stand still), commands are
    refreshed every 5--15 s like the SCUT command generator, and the tracking
    reward uses both dense exponential and squared velocity errors.  Zero
    commands additionally penalize residual base linear and yaw velocities;
    whenever the yaw-rate command is near zero the base also holds the heading
    it had when that zero-yaw segment started, and while the forward command
    is near zero it holds the XY position from the start of that stand/turn
    segment.  For forward-gait smoothness the fine-tune also penalizes base
    lateral/vertical speed and roll/pitch rates and strengthens upright,
    height and action-rate terms.
    """

    standing_fraction: float = 0.2
    standstill_command_threshold: float = 0.1
    rew_stand_lin: float = -1.0
    rew_stand_wz: float = -1.0
    rew_yaw_hold: float = -1.0
    rew_stand_xy_pose: float = -1.0
    rew_track_vx: float = 2.0
    rew_track_wz: float = 1.2
    rew_track_vx_square: float = -1.5
    rew_track_wz_square: float = -1.2
    rew_base_lin_zy: float = -0.5
    rew_base_ang_xy: float = -0.3
    rew_upright: float = 0.8
    rew_height: float = 0.8
    rew_action_rate: float = -0.02
    command_resample_time_range: tuple[float, float] = (5.0, 15.0)
