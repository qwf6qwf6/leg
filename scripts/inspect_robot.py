#!/usr/bin/env python3
"""Interactive V2 robot model inspection (no policy, no gravity).

This opens the real V2 USD through the normal Isaac Lab environment, but
disables gravity and all joint drives so the robot floats in its initial pose.
You can then hold Shift + left mouse and drag links to check whether every
joint moves (and use Tools > Physics > Physics Inspector for the joint list).

CPU PhysX is forced because mouse-driven addForce/addTorque on articulation
links is rejected when the scene's direct GPU API is enabled.
"""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive wheel-legged model inspection.")
    parser.add_argument("--task", type=str, default="Robotics-WheelLegged-V2-Flat-Play-v0")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    # Append AppLauncher arguments before parsing.
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()

    if args_cli.headless:
        raise SystemExit("inspect_robot.py needs a GUI window; remove --headless.")
    if args_cli.device != "cpu":
        print(f"[inspect] 强制使用 CPU PhysX（原 device={args_cli.device}），否则交互拖动会报 addForce 错误")
        args_cli.device = "cpu"

    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import torch

    import agent_tasks  # noqa: F401
    import agent_world  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    # Let the robot float in the initial pose: no gravity and no policy drives.
    env_cfg.sim.gravity = (0.0, 0.0, 0.0)
    env_cfg.sim.enable_scene_query_support = True

    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    raw = env.unwrapped
    robot = raw.robot

    # Remove all position/velocity/spring drives; keep only a mild joint
    # damping so the parts settle instead of flying away when dragged.
    robot.write_joint_stiffness_to_sim(0.0)
    robot.write_joint_damping_to_sim(0.2)
    raw.spring_force = None
    raw._apply_action = lambda: None

    # Prevent the normal tilt/height/timeout episode reset from moving the
    # model while it is being inspected.
    def _never_done():
        done = torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device)
        return done, done.clone()

    raw._get_dones = _never_done
    raw.sim.set_camera_view(eye=(1.8, 1.8, 1.15), target=(0.0, 0.0, 0.22))

    print(f"[inspect] task={args_cli.task}")
    print(f"[inspect] runtime joints ({robot.num_joints}):")
    for index, name in enumerate(robot.joint_names):
        print(f"[inspect]   {index:02d}: {name}")
    print("[inspect] 重力=0，关节刚度=0，阻尼=0.2，未加载策略，不会自动重置。")
    print("[inspect] PhysX 使用 CPU，保证 Shift+鼠标左键拖动可以施加交互力。")
    print("[inspect] 按住 Shift + 鼠标左键拖动任意刚体/轮子；右键旋转视角，滚轮缩放。")
    print("[inspect] 按 R 把被甩飞的模型重置回初始位姿。")
    print("[inspect] 关节/驱动属性：Tools > Physics > Physics Inspector。")
    print("[inspect] 如果某个应可动关节拖不动，说明该关节被锁死或自由度缺失。")

    reset_requested = [False]
    keyboard_subscription = None
    try:
        import carb
        import omni

        app_window = omni.appwindow.get_default_app_window()
        input_interface = carb.input.acquire_input_interface()
        keyboard = app_window.get_keyboard()

        def _on_keyboard_event(event, *args, **kwargs):
            key_name = event.input if isinstance(event.input, str) else event.input.name
            if event.type == carb.input.KeyboardEventType.KEY_PRESS and key_name == "R":
                reset_requested[0] = True
            return True

        keyboard_subscription = input_interface.subscribe_to_keyboard_events(
            keyboard, _on_keyboard_event
        )
    except Exception as exc:
        print(f"[inspect] 键盘 R 重置不可用: {exc}")

    actions = torch.zeros(env.action_space.shape, device=raw.device)
    while simulation_app.is_running():
        with torch.inference_mode():
            if reset_requested[0]:
                reset_requested[0] = False
                env.reset()
                raw.sim.set_camera_view(eye=(1.8, 1.8, 1.15), target=(0.0, 0.0, 0.22))
                print("[inspect] 已通过 R 重置模型到初始位姿")
            env.step(actions)

    env.close()


if __name__ == "__main__":
    main()
