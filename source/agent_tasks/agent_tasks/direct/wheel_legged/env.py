"""Flat-ground wheel-legged environment driven by model manifests.

The environment is intentionally independent of the SCUT V14 task.  It takes a
profile id from its generated subclass, injects the profile's USD/actuators and
resolves all joints by explicit name.  No joint order is inferred from the USD
tree traversal.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_apply_inverse, sample_uniform

from agent_world.robots import ProfileError, RobotProfile, load_profile

from .env_cfg import (
    WheelLeggedFlatEnvCfg,
    build_articulation_cfg,
)


class WheelLeggedFlatEnv(DirectRLEnv):
    """Direct RL environment for a 4-hip + 2-wheel wheel-legged robot."""

    cfg: WheelLeggedFlatEnvCfg

    # Set by generated subclasses.  Keeping this a class attribute means the
    # task name alone determines the profile, while the manifest supplies data.
    PROFILE_ID: str = ""
    OBSERVATION_DIM: int = 25

    def __init__(
        self,
        cfg: WheelLeggedFlatEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        if not self.PROFILE_ID:
            raise ProfileError("WheelLeggedFlatEnv must be registered through a profile subclass")
        profile = load_profile(self.PROFILE_ID)
        profile.validate_flat_task_layout()
        self.profile: RobotProfile = profile

        # The base class builds spaces, scene and buffers in __init__, so the
        # model-specific configuration must be injected before calling super().
        cfg.robot_cfg = build_articulation_cfg(profile)
        cfg.profile_id = profile.profile_id
        cfg.model_fingerprint = profile.fingerprint
        cfg.action_space = profile.action_dim
        self.observation_dim = self.OBSERVATION_DIM
        if profile.observe_base_lin_vel:
            self.observation_dim += 3
        if profile.observe_base_height:
            self.observation_dim += 1
        cfg.observation_space = self.observation_dim

        super().__init__(cfg, render_mode, **kwargs)

        self._resolve_joints()
        self._wheel_lock_positions = self.robot.data.default_joint_pos[
            :, self.wheel_ids
        ].clone()
        if bool(getattr(cfg, "lock_wheels", False)):
            self._configure_wheel_lock()
        self._init_buffers()

    # ------------------------------------------------------------------ model
    def _resolve_joints(self) -> None:
        runtime_names = list(self.robot.joint_names)
        if self.profile.expected_runtime_joints is not None:
            if self.robot.num_joints != self.profile.expected_runtime_joints:
                raise ProfileError(
                    f"{self.profile.profile_id}: expected {self.profile.expected_runtime_joints} "
                    f"articulation joints after USD import, got {self.robot.num_joints}. "
                    f"Loaded joints: {runtime_names}"
                )
        if self.profile.expected_rigid_bodies is not None:
            if self.robot.num_bodies != self.profile.expected_rigid_bodies:
                raise ProfileError(
                    f"{self.profile.profile_id}: expected {self.profile.expected_rigid_bodies} "
                    f"bodies, got {self.robot.num_bodies}"
                )
        missing = [name for name in self.profile.action_joint_names if name not in runtime_names]
        if missing:
            raise ProfileError(
                f"{self.profile.profile_id}: action joints missing from articulation: {missing}. "
                f"Loaded joints: {runtime_names}"
            )
        spring_names = list(self.profile.spring_joint_names)
        missing_spring = [name for name in spring_names if name not in runtime_names]
        if missing_spring:
            raise ProfileError(
                f"{self.profile.profile_id}: spring joints missing from articulation: "
                f"{missing_spring}. Loaded joints: {runtime_names}"
            )
        # Resolve by explicit name, never by USD traversal order.
        index = {name: i for i, name in enumerate(runtime_names)}
        self.hip_ids = [index[name] for name in self.profile.hip_joint_names]
        self.wheel_ids = [index[name] for name in self.profile.wheel_joint_names]
        self.spring_ids = [index[name] for name in spring_names]
        self.action_ids = self.hip_ids + self.wheel_ids
        self._joint_lower = torch.tensor(
            [
                j.lower if j.lower is not None else -torch.inf
                for j in self.profile.hip_joints
            ],
            dtype=torch.float,
            device=self.device,
        )
        self._joint_upper = torch.tensor(
            [
                j.upper if j.upper is not None else torch.inf
                for j in self.profile.hip_joints
            ],
            dtype=torch.float,
            device=self.device,
        )

    def _configure_wheel_lock(self) -> None:
        """Make the wheel position targets stiff enough to act as a brake."""
        actuators = getattr(self.robot, "actuators", None)
        wheel_actuator = (
            actuators.get("wheels") if isinstance(actuators, dict) else None
        )
        if wheel_actuator is None:
            print(
                f"[WARNING] {self.profile.profile_id}: 未找到 wheels 执行器，无法锁定轮子"
            )
            return
        for name, value in (
            ("stiffness", 80.0),
            ("damping", 8.0),
            ("effort_limit", 15.0),
            ("effort_limit_sim", 15.0),
        ):
            tensor = getattr(wheel_actuator, name, None)
            if torch.is_tensor(tensor):
                with torch.no_grad():
                    tensor.fill_(value)
        print(
            f"[INFO] 回放锁定轮子：{self.profile.profile_id} 轮关节固定为"
            f" {self._wheel_lock_positions[0].tolist()} rad"
        )
        try:
            # Hard-lock the wheel joints in PhysX as well: zero position range
            # and zero allowed joint velocity.  This stops the position servo
            # from chattering against ground contact.
            self.robot.write_joint_position_limit_to_sim(
                torch.zeros(
                    (self.num_envs, len(self.wheel_ids), 2),
                    device=self.device,
                ),
                joint_ids=self.wheel_ids,
                warn_limit_violation=False,
            )
            self.robot.write_joint_velocity_limit_to_sim(
                torch.zeros(
                    (self.num_envs, len(self.wheel_ids)),
                    device=self.device,
                ),
                joint_ids=self.wheel_ids,
            )
        except Exception as exc:
            print(f"[WARNING] 轮关节硬限位写入失败，退回位置伺服锁定: {exc}")

    def _init_buffers(self) -> None:
        n = self.num_envs
        self.actions = torch.zeros(n, self.profile.action_dim, device=self.device)
        self.previous_actions = torch.zeros_like(self.actions)

        self.hip_signs = torch.tensor(
            [j.sign for j in self.profile.hip_joints], dtype=torch.float, device=self.device
        )
        self.wheel_signs = torch.tensor(
            [j.sign for j in self.profile.wheel_joints], dtype=torch.float, device=self.device
        )
        self.hip_defaults = torch.tensor(
            [j.default for j in self.profile.hip_joints], dtype=torch.float, device=self.device
        )
        # The semantic wheel action is a forward wheel speed command; wheel
        # defaults are raw zero and therefore need no subtraction.
        self.hip_action_scale = float(self.profile.hip_action_scale)
        self.wheel_velocity_scale = float(self.profile.wheel_velocity_scale)
        self.spring_force = None
        if self.profile.spring is not None:
            self.spring_force = torch.full(
                (n, len(self.spring_ids)),
                float(self.profile.spring.force),
                dtype=torch.float,
                device=self.device,
            )

        # Shared [vx, vy, wz] storage.  The SCUT keyboard controller writes
        # ``env.command[...]`` in Direct mode, while the native curriculum writes
        # the same values through the views below.  ``height_cmd`` is its alias.
        self.command = torch.zeros(n, 3, device=self.device)
        self.cmd_vx = self.command[:, 0]
        self.cmd_wz = self.command[:, 2]
        self.cmd_height = torch.full(
            (n,),
            float(self.profile.initial_base_height),
            device=self.device,
        )
        self.height_cmd = self.cmd_height
        self._manual_commands = False
        self._command_resample_timer = torch.zeros(n, device=self.device)
        self._yaw_hold_ref = torch.zeros(n, device=self.device)
        self._yaw_hold_active_prev = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._stand_xy_ref = torch.zeros(n, 2, device=self.device)
        self._stand_xy_active_prev = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.cmd_scale = float(self.profile.commands.scale_init)
        if self.cfg.command_scale_override is not None:
            self.cmd_scale = float(self.cfg.command_scale_override)
        self._training_progress_step_offset = 0
        self._gravity_vec = torch.tensor(
            [0.0, 0.0, -1.0], dtype=torch.float, device=self.device
        ).repeat(n, 1)
        self._up_axis = torch.tensor(
            [0.0, 0.0, 1.0], dtype=torch.float, device=self.device
        )

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        if self.cfg.robot_cfg is None:
            raise RuntimeError("robot_cfg was not resolved from a model profile")
        self.robot = Articulation(self.cfg.robot_cfg)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.robot
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # --------------------------------------------------------------- commands
    def _periodic_command_resampling_enabled(self) -> bool:
        return (
            not self._manual_commands
            and self.cfg.command_scale_override is None
            and self.cfg.command_resample_time_range is not None
        )

    def _resample_commands(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        if self._manual_commands:
            self.cmd_scale = 1.0
            self._clamp_manual_commands()
            return
        n = len(env_ids)
        if self.cfg.command_scale_override is not None:
            scale = float(self.cfg.command_scale_override)
        else:
            ramp = int(self.profile.commands.ramp_steps)
            # On resume the runner tells us its iteration; translate that into
            # the env-step position of the command curriculum so a resumed run
            # does not silently restart the curriculum from scale_init.
            curriculum_step = float(self.common_step_counter) + float(
                self._training_progress_step_offset
            )
            progress = (
                1.0
                if ramp <= 0
                else min(1.0, max(0.0, curriculum_step / ramp))
            )
            start = float(self.profile.commands.scale_init)
            scale = start + (1.0 - start) * progress
        self.cmd_scale = scale
        vx_lo, vx_hi = self.profile.commands.vx_range
        wz_lo, wz_hi = self.profile.commands.wz_range
        self.cmd_vx[env_ids] = sample_uniform(vx_lo * scale, vx_hi * scale, (n,), self.device)
        self.cmd_wz[env_ids] = sample_uniform(wz_lo * scale, wz_hi * scale, (n,), self.device)
        h_lo, h_hi = self.profile.commands.height_range
        self.cmd_height[env_ids] = sample_uniform(h_lo, h_hi, (n,), self.device)
        if self.cfg.standing_fraction > 0.0:
            standing = torch.rand(n, device=self.device) < float(self.cfg.standing_fraction)
            self.cmd_vx[env_ids] = torch.where(
                standing, torch.zeros_like(self.cmd_vx[env_ids]), self.cmd_vx[env_ids]
            )
            self.cmd_wz[env_ids] = torch.where(
                standing, torch.zeros_like(self.cmd_wz[env_ids]), self.cmd_wz[env_ids]
            )
        if self._periodic_command_resampling_enabled():
            time_lo, time_hi = self.cfg.command_resample_time_range
            self._command_resample_timer[env_ids] = torch.clamp(
                sample_uniform(float(time_lo), float(time_hi), (n,), self.device),
                min=0.1,
            )

    def _clamp_manual_commands(self) -> None:
        """Keep operator commands inside the policy's trained command ranges."""
        vx_lo, vx_hi = self.profile.commands.vx_range
        wz_lo, wz_hi = self.profile.commands.wz_range
        h_lo, h_hi = self.profile.commands.height_range
        self.cmd_vx.clamp_(float(vx_lo), float(vx_hi))
        self.cmd_wz.clamp_(float(wz_lo), float(wz_hi))
        self.cmd_height.clamp_(float(h_lo), float(h_hi))

    def enable_manual_commands(self) -> None:
        """Use externally supplied commands (keyboard/teleop) instead of sampling.

        The SCUT keyboard controller writes ``env.command`` and ``env.height_cmd``;
        in this mode reset keeps those operator commands instead of resampling a
        random command.
        """
        self._manual_commands = True
        self.command[:, 1].zero_()
        self._clamp_manual_commands()

    def set_training_progress(
        self,
        iteration: int | None = None,
        mean_total_reward: float | None = None,
    ) -> None:
        """Anchor the env-step curriculum to the runner iteration on resume.

        ``train_compat.py`` calls this once before training.  The SCUT V14 env
        has the same hook.  Without it, a resumed run's ``common_step_counter``
        starts at zero and its command curriculum restarts from ``scale_init``.
        """

        if iteration is not None:
            steps_per_iteration = int(
                getattr(self.cfg, "training_progress_steps_per_iteration", 24)
            )
            self._training_progress_step_offset = (
                max(int(iteration), 0) * steps_per_iteration
                - int(self.common_step_counter)
            )
        # Kept for signature parity with the SCUT hook; no reward logging here.
        _ = mean_total_reward

    # ------------------------------------------------------------------ action
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # ``previous_actions`` is the action applied on the previous control
        # step, which is what the action-rate reward and observation should see.
        self.previous_actions.copy_(self.actions)
        self.actions.copy_(torch.clamp(actions, -1.0, 1.0))
        if self._manual_commands:
            self._clamp_manual_commands()
        elif self._periodic_command_resampling_enabled():
            control_dt = float(self.cfg.sim.dt) * float(self.cfg.decimation)
            self._command_resample_timer -= control_dt
            due = torch.nonzero(self._command_resample_timer <= 0.0, as_tuple=False).flatten()
            if due.numel() > 0:
                self._resample_commands(due)

    def _apply_action(self) -> None:
        hip_actions = self.actions[:, : len(self.hip_ids)]
        wheel_actions = self.actions[:, len(self.hip_ids) :]

        hip_targets = (
            self.hip_defaults.unsqueeze(0)
            + self.hip_signs.unsqueeze(0) * self.hip_action_scale * hip_actions
        )
        hip_targets = torch.maximum(torch.minimum(hip_targets, self._joint_upper), self._joint_lower)
        self.robot.set_joint_position_target(hip_targets, joint_ids=self.hip_ids)

        if bool(getattr(self.cfg, "lock_wheels", False)):
            # Playback-only wheel lock: ignore the policy's wheel commands and
            # hold the wheel joints at their reset angle.  The hip policy is
            # untouched and no retraining is required.
            self.robot.set_joint_velocity_target(
                torch.zeros_like(self._wheel_lock_positions),
                joint_ids=self.wheel_ids,
            )
            self.robot.set_joint_position_target(
                self._wheel_lock_positions,
                joint_ids=self.wheel_ids,
            )
        else:
            wheel_targets = self.wheel_signs.unsqueeze(0) * self.wheel_velocity_scale * wheel_actions
            self.robot.set_joint_velocity_target(wheel_targets, joint_ids=self.wheel_ids)
            # Position error is zero for the speed-controlled wheels; this is the
            # same convention used by the proven SCUT wheel velocity control.
            self.robot.set_joint_position_target(
                self.robot.data.joint_pos[:, self.wheel_ids],
                joint_ids=self.wheel_ids,
            )
        if self.spring_force is not None:
            # Constant gas-spring force, applied to the prismatic spring
            # joints through their (non-policy) actuator group.
            self.robot.set_joint_effort_target(self.spring_force, joint_ids=self.spring_ids)

    # --------------------------------------------------------------- observation
    def _get_observations(self) -> torch.Tensor:
        base_ang_vel = self.robot.data.root_ang_vel_b
        gravity = quat_apply_inverse(self.robot.data.root_quat_w, self._gravity_vec)
        hip_pos = self.robot.data.joint_pos[:, self.hip_ids]
        hip_vel = self.robot.data.joint_vel[:, self.hip_ids]
        wheel_vel = self.robot.data.joint_vel[:, self.wheel_ids]

        # Signed quantities make left and right legs comparable even though
        # their raw joint axes point in opposite directions.
        hip_pos_sem = self.hip_signs.unsqueeze(0) * (hip_pos - self.hip_defaults.unsqueeze(0))
        hip_vel_sem = self.hip_signs.unsqueeze(0) * hip_vel
        wheel_vel_sem = self.wheel_signs.unsqueeze(0) * wheel_vel

        obs = torch.cat(
            [
                torch.stack([self.cmd_vx, self.cmd_wz, self.cmd_height], dim=-1),
                base_ang_vel * 0.5,
                gravity,
                hip_pos_sem,
                hip_vel_sem * 0.1,
                wheel_vel_sem * 0.1,
                self.actions,
            ],
            dim=-1,
        )
        if self.profile.observe_base_lin_vel:
            # V2 gains actual base velocity feedback; the legacy V1 interface
            # must remain exactly 25-D for its existing checkpoints.
            obs = torch.cat([obs, self.robot.data.root_lin_vel_b * 0.5], dim=-1)
        if self.profile.observe_base_height:
            base_height = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            obs = torch.cat([obs, base_height.unsqueeze(-1)], dim=-1)
        if obs.shape[-1] != self.observation_dim:
            raise RuntimeError(f"observation dim {obs.shape[-1]} != {self.observation_dim}")
        return obs

    # ------------------------------------------------------------------ reward
    def _get_rewards(self) -> torch.Tensor:
        root_quat = self.robot.data.root_quat_w
        roll, pitch = _euler_from_quat(root_quat)
        yaw = _yaw_from_quat(root_quat)
        vx = self.robot.data.root_lin_vel_b[:, 0]
        vy = self.robot.data.root_lin_vel_b[:, 1]
        vz = self.robot.data.root_lin_vel_b[:, 2]
        wz = self.robot.data.root_ang_vel_b[:, 2]
        wx = self.robot.data.root_ang_vel_b[:, 0]
        wy = self.robot.data.root_ang_vel_b[:, 1]
        base_h = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]

        reward = self.cfg.rew_alive * torch.ones(self.num_envs, device=self.device)
        reward = reward + self.cfg.rew_track_vx * torch.exp(-2.0 * (vx - self.cmd_vx) ** 2)
        reward = reward + self.cfg.rew_track_wz * torch.exp(-2.0 * (wz - self.cmd_wz) ** 2)
        reward = reward + self.cfg.rew_track_vx_square * (vx - self.cmd_vx) ** 2
        reward = reward + self.cfg.rew_track_wz_square * (wz - self.cmd_wz) ** 2
        reward = reward + self.cfg.rew_base_lin_zy * (torch.abs(vy) + torch.abs(vz))
        reward = reward + self.cfg.rew_base_ang_xy * (torch.abs(wx) + torch.abs(wy))
        stand_lin_active = torch.abs(self.cmd_vx) < float(
            self.cfg.standstill_command_threshold
        )
        stand_lin_mask = stand_lin_active.to(torch.float)
        yaw_hold_active = torch.abs(self.cmd_wz) < float(
            self.cfg.standstill_command_threshold
        )
        stand_wz_mask = yaw_hold_active.to(torch.float)
        reward = reward + self.cfg.rew_stand_lin * (
            torch.abs(vx) + torch.abs(vy)
        ) * stand_lin_mask
        reward = reward + self.cfg.rew_stand_wz * torch.abs(wz) * stand_wz_mask
        xy = self.robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
        stand_xy_new = stand_lin_active & ~self._stand_xy_active_prev
        self._stand_xy_ref = torch.where(
            stand_xy_new.unsqueeze(-1), xy, self._stand_xy_ref
        )
        xy_err_sq = torch.sum((xy - self._stand_xy_ref) ** 2, dim=-1)
        reward = reward + self.cfg.rew_stand_xy_pose * xy_err_sq * stand_lin_mask
        self._stand_xy_active_prev.copy_(stand_lin_active)
        yaw_hold_new = yaw_hold_active & ~self._yaw_hold_active_prev
        self._yaw_hold_ref = torch.where(yaw_hold_new, yaw, self._yaw_hold_ref)
        yaw_err = torch.atan2(
            torch.sin(yaw - self._yaw_hold_ref),
            torch.cos(yaw - self._yaw_hold_ref),
        )
        reward = reward + self.cfg.rew_yaw_hold * yaw_err**2 * stand_wz_mask
        self._yaw_hold_active_prev.copy_(yaw_hold_active)
        reward = reward + self.cfg.rew_upright * torch.exp(
            -self.cfg.upright_scale * (roll**2 + pitch**2)
        )
        reward = reward + self.cfg.rew_height * torch.exp(
            -((base_h - self.cmd_height) / self.cfg.height_sigma) ** 2
        )
        reward = reward + self.cfg.rew_action_rate * torch.mean(
            (self.actions - self.previous_actions) ** 2, dim=-1
        )
        torques = self.robot.data.applied_torque[:, self.action_ids]
        reward = reward + self.cfg.rew_torque * torch.sum(torques**2, dim=-1)
        reward = reward + self.cfg.rew_terminated * self.reset_terminated.to(torch.float)
        return reward

    # -------------------------------------------------------------------- done
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        roll, pitch = _euler_from_quat(self.robot.data.root_quat_w)
        base_h = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        tilt_bad = (torch.abs(roll) > self.profile.max_tilt_rad) | (
            torch.abs(pitch) > self.profile.max_tilt_rad
        )
        too_low = base_h < self.profile.min_base_height
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return tilt_bad | too_low, time_out

    # ------------------------------------------------------------------- reset
    def _reset_idx(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        elif not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(list(env_ids), device=self.device, dtype=torch.long)
        super()._reset_idx(env_ids)
        n = len(env_ids)
        if n == 0:
            return

        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self.scene.env_origins[env_ids]
        root_state[:, :2] += sample_uniform(-0.03, 0.03, (n, 2), self.device)
        root_state[:, 2] += sample_uniform(-0.01, 0.01, (n,), self.device)
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        # Perturb only the action joints.  Passive joints start at the manifest's
        # default pose so the closed-chain constraints are not shocked at reset.
        hip_noise = sample_uniform(-0.03, 0.03, (n, len(self.hip_ids)), self.device)
        joint_pos[:, self.hip_ids] += hip_noise
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        self.actions[env_ids] = 0.0
        self.previous_actions[env_ids] = 0.0
        # A newly reset episode must establish a fresh zero-yaw heading
        # reference on its first reward step.
        self._yaw_hold_active_prev[env_ids] = False
        self._stand_xy_active_prev[env_ids] = False
        self._resample_commands(env_ids)


def _euler_from_quat(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return roll and pitch from an (w, x, y, z) quaternion."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def _yaw_from_quat(quat: torch.Tensor) -> torch.Tensor:
    """Return yaw about the world z axis from an (w, x, y, z) quaternion."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _sanitize_class_suffix(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text)


def get_profile_env_class(profile_id: str) -> type[WheelLeggedFlatEnv]:
    """Return (and lazily create) the env subclass for a profile id."""
    name = f"WheelLeggedFlatEnv_{_sanitize_class_suffix(profile_id)}"
    existing = globals().get(name)
    if existing is not None:
        return existing
    cls = type(
        name,
        (WheelLeggedFlatEnv,),
        {
            "PROFILE_ID": profile_id,
            "__module__": __name__,
            "__doc__": f"Wheel-legged flat env for profile {profile_id}.",
        },
    )
    globals()[name] = cls
    return cls
