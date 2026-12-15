#!/usr/bin/env python3
"""Reusable Isaac Lab smoke test for a wheel-legged model profile.

Checks the task layout, resolved joints, observations/actions, multi-environment
state finiteness and auto-reset behavior.  Run with the project's Isaac Sim
Python environment, for example:

    PYTHONPATH=$PWD OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
        /path/to/isaac51/venv/bin/python tools/validation/isaac_env_smoke.py \
        --profile wheel_legged_v1 --num_envs 16 --steps 200 \
        --action-mode zero --command-scale 0.0

Use ``--num_envs 256 --action-mode random`` for a broader multi-env smoke.
"""
from __future__ import annotations

import argparse
import math
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="wheel_legged_v1")
    parser.add_argument("--task", default=None, help="Explicit task id (overrides --profile/--play)")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--action-mode", choices=("zero", "random"), default="random")
    parser.add_argument("--command-scale", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args_cli, app_args = parser.parse_known_args()

    from isaaclab.app import AppLauncher

    app_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(app_parser)
    app_cli = app_parser.parse_args(app_args)
    app_launcher = AppLauncher(app_cli)

    import gymnasium as gym
    import torch

    import agent_tasks  # noqa: F401  (registers generated profile tasks)
    from agent_world.robots import load_profile
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    if args_cli.task is not None:
        task = args_cli.task
        profile = None
    else:
        profile = load_profile(args_cli.profile)
        suffix = "-Flat-Play-v0" if args_cli.play else "-Flat-v0"
        task = f"{profile.task_prefix}{suffix}"

    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    if args_cli.command_scale is not None:
        env_cfg.command_scale_override = args_cli.command_scale
    if hasattr(env_cfg, "seed"):
        env_cfg.seed = args_cli.seed
    env = gym.make(task, cfg=env_cfg).unwrapped

    if profile is not None:
        if env.profile.profile_id != profile.profile_id:
            raise RuntimeError("task profile does not match requested profile")
        if env.profile.fingerprint != profile.fingerprint:
            raise RuntimeError("task profile fingerprint does not match profile")
    else:
        profile = getattr(env, "profile", None)

    action_dim = int(env.action_space.shape[-1])
    obs_dim = int(env.observation_space.shape[-1])
    print(
        f"[smoke] task={task} profile={getattr(profile, 'profile_id', None)} "
        f"fingerprint={getattr(profile, 'fingerprint', '')[:12]} num_envs={env.num_envs} "
        f"action_dim={action_dim} obs_dim={obs_dim}"
    )
    print(
        f"[smoke] bodies={env.robot.num_bodies} joints={env.robot.num_joints} "
        f"hip_ids={env.hip_ids} wheel_ids={env.wheel_ids} "
        f"action_joints={list(env.profile.action_joint_names)}"
    )
    spring_ids = list(getattr(env, "spring_ids", []))
    if profile is not None and profile.spring is not None:
        print(
            f"[smoke] spring_joints={list(profile.spring_joint_names)} "
            f"spring_ids={spring_ids} mode={profile.spring.mode} "
            f"force={profile.spring.force} N/joint"
        )
        assert len(spring_ids) == len(profile.spring_joint_names), "spring joints were not resolved"
        assert env.spring_force is not None, "spring force buffer was not created"
        assert torch.allclose(
            env.spring_force,
            torch.full_like(env.spring_force, float(profile.spring.force)),
        ), "spring force buffer does not match the manifest"
    if profile is not None:
        expected_joints = int(profile.expected_runtime_joints)
        expected_bodies = int(profile.expected_rigid_bodies)
        assert env.robot.num_joints == expected_joints, "runtime joint count mismatch"
        assert env.robot.num_bodies == expected_bodies, "runtime body count mismatch"
        assert action_dim == profile.action_dim, "action dimension mismatch"
    assert env.num_envs == args_cli.num_envs
    assert action_dim == 6

    observation, _ = env.reset(seed=args_cli.seed)
    assert observation.shape == (env.num_envs, obs_dim)
    assert torch.isfinite(observation).all()
    assert torch.isfinite(env.robot.data.root_pos_w).all()
    assert torch.isfinite(env.robot.data.root_quat_w).all()
    assert torch.isfinite(env.robot.data.joint_pos).all()
    assert torch.isfinite(env.robot.data.joint_vel).all()

    env_origins = env.scene.env_origins
    assert env_origins.shape == (env.num_envs, 3)
    if env.num_envs > 1:
        assert torch.unique(env_origins[:, :2], dim=0).shape[0] == env.num_envs, (
            "environment origins are not distinct"
        )

    generator = torch.Generator(device=env.device)
    generator.manual_seed(args_cli.seed)
    total_reward = torch.zeros(env.num_envs, device=env.device)
    terminations = 0
    timeouts = 0
    nan_count = 0
    min_height = math.inf
    max_height = -math.inf
    max_tilt = 0.0
    start = time.perf_counter()
    for _ in range(args_cli.steps):
        if args_cli.action_mode == "zero":
            actions = torch.zeros(env.num_envs, action_dim, device=env.device)
        else:
            actions = torch.empty(env.num_envs, action_dim, device=env.device)
            actions.uniform_(-1.0, 1.0, generator=generator)
        observation, reward, terminated, timeout, _ = env.step(actions)
        if not torch.isfinite(observation).all() or not torch.isfinite(reward).all():
            nan_count += 1
        if not torch.isfinite(env.robot.data.root_pos_w).all():
            nan_count += 1
        height = env.robot.data.root_pos_w[:, 2] - env_origins[:, 2]
        min_height = min(min_height, float(height.min()))
        max_height = max(max_height, float(height.max()))
        total_reward += reward
        terminations += int(terminated.sum())
        timeouts += int(timeout.sum())

        # Roll/pitch from root quaternion (w, x, y, z).
        quat = env.robot.data.root_quat_w
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1.0, 1.0))
        max_tilt = max(max_tilt, float(torch.maximum(roll.abs(), pitch.abs()).max()))
        assert torch.isfinite(observation).all(), "non-finite observation"
        assert torch.isfinite(env.robot.data.joint_pos).all(), "non-finite joint state"

    elapsed = time.perf_counter() - start
    mean_reward = float(total_reward.mean()) / args_cli.steps
    print(
        f"[smoke] steps={args_cli.steps} elapsed={elapsed:.1f}s "
        f"steps/s={args_cli.steps * env.num_envs / max(elapsed, 1e-9):.0f}"
    )
    print(
        f"[smoke] mean_reward_per_env_step={mean_reward:.3f} "
        f"terminations={terminations} timeouts={timeouts} nonfinite={nan_count} "
        f"height=[{min_height:.3f},{max_height:.3f}] max_tilt={max_tilt:.3f}"
    )
    # In zero-action, zero-command mode the springless V1 model settles
    # without falling.  A gas-spring profile (V2) intentionally stands on the
    # springs and needs a learned balancer, so its zero-action smoke is allowed
    # to terminate and must not inherit the V1 stability assertion.
    if (
        args_cli.action_mode == "zero"
        and args_cli.command_scale == 0.0
        and getattr(env, "spring_force", None) is None
    ):
        assert terminations == 0, "zero-action stability test terminated an environment"
    assert nan_count == 0, "non-finite state/observation appeared during smoke test"
    print("[smoke] PASS")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
