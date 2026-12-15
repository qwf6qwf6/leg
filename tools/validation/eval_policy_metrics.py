#!/usr/bin/env python3
"""Headless fixed-command evaluation for wheel-legged checkpoints.

Mirrors the SCUT evaluation idea: settle with zero command, then hold fixed
forward/backward/turn commands and report tracking, base height, tilt and
falls.  No GUI window is opened.

Example:

    env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
      tools/validation/eval_policy_metrics.py \
      --profile wheel_legged_v1 \
      --checkpoint pretrained/wheel_legged_v1_flat/model_299.pt \
      --num_envs_per_scenario 2 --headless
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "source" / "agent_world"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "rsl_rl"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="wheel_legged_v1")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num_envs_per_scenario", type=int, default=2)
    parser.add_argument("--stand_steps", type=int, default=150)
    parser.add_argument("--command_steps", type=int, default=400)
    parser.add_argument("--height-command", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()
    app_launcher = AppLauncher(args_cli)

    import torch
    import gymnasium as gym

    import agent_tasks  # noqa: F401
    from agent_world.robots import load_profile
    from agent_world.robots.checkpoint import (
        CheckpointModelMismatch,
        validate_checkpoint_for_task,
    )
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner
    from rsl_rl_vecenv_wrapper_2x import RslRlVecEnvWrapper

    profile = load_profile(args_cli.profile)
    task = f"{profile.task_prefix}-Flat-Play-v0"
    try:
        validate_checkpoint_for_task(task, args_cli.checkpoint)
    except CheckpointModelMismatch as exc:
        print(f"[ERROR]: {exc}", flush=True)
        os._exit(1)

    # Commands are within the v1 manifest ranges (|vx| <= 0.8, |wz| <= 1.2).
    scenarios = [
        ("forward_0.6", 0.6, 0.0),
        ("backward_0.6", -0.6, 0.0),
        ("turn_left_1.0", 0.0, 1.0),
        ("turn_right_1.0", 0.0, -1.0),
        ("forward_turn", 0.6, 0.8),
        ("backward_turn", -0.6, -0.8),
        ("forward_0.8", 0.8, 0.0),
        ("turn_left_1.2", 0.0, 1.2),
    ]
    scenarios = [s for s in scenarios if s[1] >= profile.commands.vx_range[0] and s[1] <= profile.commands.vx_range[1] and s[2] >= profile.commands.wz_range[0] and s[2] <= profile.commands.wz_range[1]]
    if not scenarios:
        raise RuntimeError("no evaluation scenarios fit the profile command range")
    per = args_cli.num_envs_per_scenario
    if per < 1:
        raise SystemExit("--num_envs_per_scenario must be >= 1")
    num_envs = len(scenarios) * per
    device = str(args_cli.device) if args_cli.device is not None else "cuda:0"

    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = num_envs
    if hasattr(env_cfg, "seed"):
        env_cfg.seed = args_cli.seed
    env_cfg.sim.device = device
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")

    torch.manual_seed(args_cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args_cli.seed)

    env = gym.make(task, cfg=env_cfg)
    raw = env.unwrapped
    raw_device = raw.device
    scenario_index = torch.arange(num_envs, device=raw_device) // per
    scenario_vx = torch.tensor([s[1] for s in scenarios], device=raw_device)[scenario_index]
    scenario_wz = torch.tensor([s[2] for s in scenarios], device=raw_device)[scenario_index]
    stand_vx = torch.zeros(num_envs, device=raw_device)
    stand_wz = torch.zeros(num_envs, device=raw_device)
    eval_height = torch.full((num_envs,), float(args_cli.height_command), device=raw_device)

    raw._eval_vx = stand_vx.clone()
    raw._eval_wz = stand_wz.clone()
    raw._eval_height = eval_height.clone()

    def _fixed_resample(self, env_ids):  # noqa: ANN001
        self.cmd_vx[env_ids] = self._eval_vx[env_ids]
        self.cmd_wz[env_ids] = self._eval_wz[env_ids]
        self.cmd_height[env_ids] = self._eval_height[env_ids]
        self.cmd_scale = 1.0

    raw._resample_commands = types.MethodType(_fixed_resample, raw)
    raw.cmd_vx.copy_(raw._eval_vx)
    raw.cmd_wz.copy_(raw._eval_wz)
    raw.cmd_height.copy_(raw._eval_height)

    env_wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(
        env_wrapped,
        agent_cfg.to_dict(),
        log_dir=None,
        device=device,
    )
    runner.load(str(args_cli.checkpoint.resolve()), load_optimizer=False)
    policy = runner.get_inference_policy(device=device)

    def _roll_pitch(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1.0, 1.0))
        return roll, pitch

    def _current_metrics() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        root_lin = raw.robot.data.root_lin_vel_b
        root_ang = raw.robot.data.root_ang_vel_b
        quat = raw.robot.data.root_quat_w
        roll, pitch = _roll_pitch(quat)
        height = raw.robot.data.root_pos_w[:, 2] - raw.scene.env_origins[:, 2]
        return (
            root_lin[:, 0].detach().cpu().clone(),
            root_ang[:, 2].detach().cpu().clone(),
            torch.maximum(roll.abs(), pitch.abs()).detach().cpu().clone(),
            height.detach().cpu().clone(),
        )

    obs, _ = env_wrapped.reset()
    stand_falls = 0
    with torch.no_grad():
        for _ in range(args_cli.stand_steps):
            actions = policy(obs)
            obs, _, dones, _ = env_wrapped.step(actions)
            stand_falls += int(dones.sum().item())

        raw._eval_vx = scenario_vx.clone()
        raw._eval_wz = scenario_wz.clone()
        raw.cmd_vx.copy_(raw._eval_vx)
        raw.cmd_wz.copy_(raw._eval_wz)
        raw.cmd_height.copy_(raw._eval_height)
        # Refresh the observation so the policy sees the new commands immediately.
        obs = raw._get_observations()

        records = {key: [] for key in ("vx", "wz", "height", "tilt", "done", "err_vx", "err_wz")}
        command_falls = 0
        for _ in range(args_cli.command_steps):
            actions = policy(obs)
            obs, _, dones, _ = env_wrapped.step(actions)
            vx, wz, tilt, height = _current_metrics()
            done = dones.detach().cpu().bool()
            command_falls += int(done.sum().item())
            records["vx"].append(vx)
            records["wz"].append(wz)
            records["height"].append(height)
            records["tilt"].append(tilt)
            records["done"].append(done)
            records["err_vx"].append((vx - scenario_vx.cpu()).abs())
            records["err_wz"].append((wz - scenario_wz.cpu()).abs())
            if not torch.isfinite(obs).all():
                raise RuntimeError("non-finite observation during evaluation")

    stacked = {key: torch.stack(value) for key, value in records.items()}
    alive = ~stacked["done"]

    rows = []
    print(f"[eval] checkpoint={args_cli.checkpoint} profile={profile.profile_id}")
    print(f"[eval] fingerprint={profile.fingerprint} num_envs={num_envs} per_scenario={per}")
    print(
        f"[eval] stand_steps={args_cli.stand_steps} stand_falls={stand_falls} "
        f"command_steps={args_cli.command_steps} command_falls={command_falls}"
    )
    print(
        f"{'scenario':<16} {'vx_cmd':>7} {'wz_cmd':>7} {'vx_mean':>8} "
        f"{'|vx_err|':>9} {'wz_mean':>8} {'|wz_err|':>9} {'height':>8} "
        f"{'max_tilt':>9} {'falls':>6}"
    )
    for index, (name, vx_cmd, wz_cmd) in enumerate(scenarios):
        start = index * per
        end = start + per
        mask = alive[:, start:end]
        count = int(mask.sum().item())
        if count == 0:
            rows.append({"scenario": name, "vx_cmd": vx_cmd, "wz_cmd": wz_cmd, "samples": 0})
            print(f"{name:<16} {vx_cmd:7.2f} {wz_cmd:7.2f} {'n/a':>8} {'n/a':>9} {'n/a':>8} {'n/a':>9} {'n/a':>8} {'n/a':>9} {0:6d}")
            continue
        def masked_mean(key: str) -> float:
            return float(stacked[key][:, start:end][mask].mean().item())
        vx_mean = masked_mean("vx")
        vx_err = masked_mean("err_vx")
        wz_mean = masked_mean("wz")
        wz_err = masked_mean("err_wz")
        height_mean = masked_mean("height")
        max_tilt = float(stacked["tilt"][:, start:end][mask].max().item())
        falls = int(stacked["done"][:, start:end].sum().item())
        rows.append(
            {
                "scenario": name,
                "vx_cmd": vx_cmd,
                "wz_cmd": wz_cmd,
                "samples": count,
                "vx_mean": vx_mean,
                "abs_vx_error": vx_err,
                "wz_mean": wz_mean,
                "abs_wz_error": wz_err,
                "height_mean": height_mean,
                "max_tilt": max_tilt,
                "falls": falls,
            }
        )
        print(
            f"{name:<16} {vx_cmd:7.2f} {wz_cmd:7.2f} {vx_mean:8.3f} "
            f"{vx_err:9.3f} {wz_mean:8.3f} {wz_err:9.3f} {height_mean:8.3f} "
            f"{max_tilt:9.3f} {falls:6d}"
        )

    if args_cli.output is not None:
        args_cli.output.parent.mkdir(parents=True, exist_ok=True)
        args_cli.output.write_text(
            json.dumps(
                {
                    "checkpoint": str(args_cli.checkpoint.resolve()),
                    "profile": profile.profile_id,
                    "fingerprint": profile.fingerprint,
                    "num_envs": num_envs,
                    "per_scenario": per,
                    "stand_steps": args_cli.stand_steps,
                    "stand_falls": stand_falls,
                    "command_steps": args_cli.command_steps,
                    "command_falls": command_falls,
                    "scenarios": rows,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"[eval] wrote {args_cli.output}")

    env_wrapped.close()
    app_launcher.app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
