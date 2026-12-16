"""Keyboard camera sync and mouse disturbance helpers for manual playback."""
from __future__ import annotations

import math
import os
import time

import torch


class PlaybackInteraction:
    """Camera sync key + mouse disturbance input for a running policy.

    * W/S/A/D: translate the free viewport camera (remote-control mode).
    * C: request a one-shot camera sync (handled by the playback loop).
    * R: request an episode restart (handled by the playback loop).
    * T: same impulse-torque disturbance as Shift + left click.
    * Shift + left click (without dragging): short torque impulse on the base.
    * Shift + left drag: native Isaac Sim interactive force on the clicked link
      (requires CPU PhysX; GPU direct API rejects addForce on articulation
      links).  The drag itself is intentionally left to Isaac Sim's native
      interactive mode; this class only adds the click impulse.
    """

    def __init__(
        self,
        env,
        *,
        impulse_torque: float = 1.2,
        impulse_steps: int = 6,
        camera_controls_enabled: bool = True,
        camera_speed: float = 1.0,
    ) -> None:
        self._env = env
        self._robot = getattr(env.unwrapped, "robot", None)
        self._device = getattr(self._robot, "device", torch.device("cpu"))
        self._impulse_torque = float(impulse_torque)
        self._impulse_steps = max(int(impulse_steps), 1)
        self._impulse_remaining = 0
        self._pending_impulse = False
        self._camera_sync_requested = False
        self._restart_requested = False
        self._camera_controls_enabled = bool(camera_controls_enabled)
        self._camera_speed = float(camera_speed)
        self._last_camera_time = None
        self._press_time = None
        self._press_pos = None
        self._press_moved = False
        self._press_shift = False
        self._mouse_was_down = False
        self._last_impulse_request_time = 0.0
        self._keyboard_subscription = None
        self._mouse_subscription = None
        self._input_interface = None
        self._keyboard = None
        self._mouse = None
        self._base_body_id = 0
        if self._robot is not None:
            try:
                names = list(self._robot.body_names)
                if "base_link" in names:
                    self._base_body_id = names.index("base_link")
            except Exception:
                self._base_body_id = 0
        self._force_template = torch.zeros(
            (1, 1, 3), dtype=torch.float32, device=self._device
        )
        self._torque_template = torch.zeros(
            (1, 1, 3), dtype=torch.float32, device=self._device
        )
        self._torque_template[0, 0, 1] = self._impulse_torque
        self._body_ids = torch.tensor(
            [self._base_body_id], dtype=torch.int32, device=self._device
        )
        self._env_ids = torch.tensor([0], dtype=torch.int32, device=self._device)
        self._setup_input()

    # ------------------------------------------------------------------ input
    def _setup_input(self) -> None:
        try:
            import carb
            import omni

            self._carb = carb
            self._input_interface = carb.input.acquire_input_interface()
            app_window = omni.appwindow.get_default_app_window()
            self._keyboard = app_window.get_keyboard()
            self._mouse = app_window.get_mouse()
            self._shift_flag = getattr(
                carb.input, "KEYBOARD_MODIFIER_FLAG_SHIFT", 1
            )
            self._keyboard_subscription = (
                self._input_interface.subscribe_to_keyboard_events(
                    self._keyboard, self._on_keyboard_event
                )
            )
            self._mouse_subscription = self._input_interface.subscribe_to_mouse_events(
                self._mouse, self._on_mouse_event
            )
            print(
                "[INFO] 交互扰动输入就绪："
                + ("WASD 移动视角，" if self._camera_controls_enabled else "")
                + "C 同步视角，R 重启，"
                "Shift+左键单击冲击力矩，Shift+左键拖动持续拉力（T 也可冲击）"
            )
        except Exception as exc:
            print(f"[WARNING] 交互扰动输入初始化失败: {exc}")

    def _on_keyboard_event(self, event, *args, **kwargs):
        try:
            key_name = (
                event.input if isinstance(event.input, str) else event.input.name
            )
            if event.type == self._carb.input.KeyboardEventType.KEY_PRESS:
                if key_name == "C":
                    self._camera_sync_requested = True
                elif key_name == "T":
                    self._queue_impulse()
                elif key_name == "R":
                    self._restart_requested = True
                if key_name in {"C", "T", "R"}:
                    return True
        except Exception:
            pass
        return False

    def _on_mouse_event(self, event, *args, **kwargs):
        try:
            left_down = self._carb.input.MouseEventType.LEFT_BUTTON_DOWN
            left_up = self._carb.input.MouseEventType.LEFT_BUTTON_UP
            move = self._carb.input.MouseEventType.MOVE
            if event.type == left_down and (event.modifiers & self._shift_flag):
                self._press_time = time.monotonic()
                self._press_pos = (float(event.pixel_coords[0]), float(event.pixel_coords[1]))
                self._press_moved = False
                self._press_shift = True
            elif event.type == move and self._press_pos is not None:
                x = float(event.pixel_coords[0])
                y = float(event.pixel_coords[1])
                if math.hypot(x - self._press_pos[0], y - self._press_pos[1]) > 20.0:
                    self._press_moved = True
            elif event.type == left_up and self._press_pos is not None:
                elapsed = time.monotonic() - (self._press_time or time.monotonic())
                if self._press_shift and not self._press_moved and elapsed <= 0.8:
                    self._queue_impulse()
                self._press_time = None
                self._press_pos = None
                self._press_shift = False
            if os.environ.get("WL_DEBUG_MOUSE"):
                print(
                    f"[mouse-event] type={event.type} modifiers={event.modifiers} "
                    f"pos=({event.pixel_coords[0]:.0f},{event.pixel_coords[1]:.0f})"
                )
        except Exception:
            pass
        return False

    def _queue_impulse(self) -> None:
        now = time.monotonic()
        if now - self._last_impulse_request_time < 0.15:
            return
        self._last_impulse_request_time = now
        self._pending_impulse = True

    def poll_inputs(self) -> None:
        """Fallback polling for viewport clicks when mouse event callbacks are swallowed."""
        if self._input_interface is None or self._mouse is None or self._keyboard is None:
            return
        try:
            mouse_input = self._carb.input.MouseInput
            keyboard_input = self._carb.input.KeyboardInput
            # Carb returns a bitmask, not a bool: state-down is 1 << 3.
            state_down = 8
            mouse_down = bool(
                self._input_interface.get_mouse_button_flags(
                    self._mouse, mouse_input.LEFT_BUTTON
                )
                & state_down
            )
            shift_down = bool(
                self._input_interface.get_keyboard_button_flags(
                    self._keyboard, keyboard_input.LEFT_SHIFT
                )
                & state_down
            ) or bool(
                self._input_interface.get_keyboard_button_flags(
                    self._keyboard, keyboard_input.RIGHT_SHIFT
                )
                & state_down
            )
            coords = self._input_interface.get_mouse_coords_pixel(self._mouse)
            x = float(coords[0])
            y = float(coords[1])
            if mouse_down and not self._mouse_was_down and shift_down:
                self._press_time = time.monotonic()
                self._press_pos = (x, y)
                self._press_moved = False
                self._press_shift = True
                if os.environ.get("WL_DEBUG_MOUSE"):
                    print(f"[mouse-poll] down shift at ({x:.0f},{y:.0f})")
            elif mouse_down and self._press_pos is not None:
                if math.hypot(x - self._press_pos[0], y - self._press_pos[1]) > 20.0:
                    self._press_moved = True
            elif not mouse_down and self._mouse_was_down and self._press_pos is not None:
                elapsed = time.monotonic() - (self._press_time or time.monotonic())
                if self._press_shift and not self._press_moved and elapsed <= 0.8:
                    self._queue_impulse()
                if os.environ.get("WL_DEBUG_MOUSE"):
                    print(
                        f"[mouse-poll] up moved={self._press_moved} elapsed={elapsed:.3f}"
                    )
                self._press_time = None
                self._press_pos = None
                self._press_shift = False
            self._mouse_was_down = mouse_down
        except Exception:
            pass
        self._poll_camera_movement(time.monotonic())

    def _poll_camera_movement(self, now: float) -> None:
        if not self._camera_controls_enabled or self._keyboard is None:
            return
        try:
            keyboard_input = self._carb.input.KeyboardInput
            state_down = 8
            def down(key):
                return bool(
                    self._input_interface.get_keyboard_button_flags(
                        self._keyboard, key
                    )
                    & state_down
                )
            w = down(keyboard_input.W)
            s = down(keyboard_input.S)
            a = down(keyboard_input.A)
            d = down(keyboard_input.D)
            if not (w or s or a or d):
                self._last_camera_time = now
                return
            dt = 0.0 if self._last_camera_time is None else min(
                now - self._last_camera_time, 0.12
            )
            self._last_camera_time = now
            if dt <= 0.0:
                return
            from omni.kit.viewport.utility.camera_state import ViewportCameraState
            from pxr import Gf

            state = ViewportCameraState()
            pos = state.position_world
            target = state.target_world
            fx = float(target[0] - pos[0])
            fy = float(target[1] - pos[1])
            norm = math.hypot(fx, fy)
            if norm < 1e-5:
                fx, fy, norm = 1.0, 0.0, 1.0
            fx /= norm
            fy /= norm
            rx, ry = fy, -fx
            move_f = (1.0 if w else 0.0) - (1.0 if s else 0.0)
            move_r = (1.0 if d else 0.0) - (1.0 if a else 0.0)
            dx = (fx * move_f + rx * move_r) * self._camera_speed * dt
            dy = (fy * move_f + ry * move_r) * self._camera_speed * dt
            state.set_target_world(
                Gf.Vec3d(
                    float(target[0]) + dx,
                    float(target[1]) + dy,
                    float(target[2]),
                ),
                rotate=False,
            )
            if os.environ.get("WL_DEBUG_CAMERA"):
                print(
                    f"[camera-wasd] move=({move_f:+.0f},{move_r:+.0f}) "
                    f"eye=({float(pos[0]):.2f},{float(pos[1]):.2f},{float(pos[2]):.2f}) "
                    f"target=({float(target[0]):.2f},{float(target[1]):.2f},{float(target[2]):.2f})"
                )
        except Exception as exc:
            if os.environ.get("WL_DEBUG_MOUSE") or os.environ.get("WL_DEBUG_CAMERA"):
                print(f"[camera-wasd] failed: {exc}")

    # ------------------------------------------------------------- game loop
    def consume_camera_sync(self) -> bool:
        requested = self._camera_sync_requested
        self._camera_sync_requested = False
        return requested

    def consume_restart(self) -> bool:
        requested = self._restart_requested
        self._restart_requested = False
        return requested

    def before_step(self) -> None:
        if self._pending_impulse:
            self._pending_impulse = False
            self._impulse_remaining = self._impulse_steps
            print(
                f"[INFO] 施加外部冲击力矩（局部 Y 轴 {self._impulse_torque:.2f} N·m，"
                f"{self._impulse_steps} 个控制步）"
            )
        if self._impulse_remaining > 0:
            self._set_external_torque()

    def after_step(self) -> None:
        if self._impulse_remaining > 0:
            self._clear_external_torque()
            self._impulse_remaining -= 1

    def _set_external_torque(self) -> None:
        if self._robot is None:
            return
        composer = getattr(self._robot, "permanent_wrench_composer", None)
        if composer is not None:
            composer.set_forces_and_torques(
                forces=self._force_template,
                torques=self._torque_template,
                body_ids=self._body_ids,
                env_ids=self._env_ids,
                is_global=False,
            )
        else:
            self._robot.set_external_force_and_torque(
                forces=self._force_template,
                torques=self._torque_template,
                body_ids=[self._base_body_id],
                env_ids=[0],
                is_global=False,
            )

    def _clear_external_torque(self) -> None:
        if self._robot is None:
            return
        composer = getattr(self._robot, "permanent_wrench_composer", None)
        if composer is not None:
            composer.reset()
        else:
            self._robot.set_external_force_and_torque(
                forces=torch.zeros(0, 3, device=self._device),
                torques=torch.zeros(0, 3, device=self._device),
            )

    def close(self) -> None:
        try:
            if self._input_interface is not None:
                if self._keyboard_subscription is not None and self._keyboard is not None:
                    self._input_interface.unsubscribe_to_keyboard_events(
                        self._keyboard, self._keyboard_subscription
                    )
                if self._mouse_subscription is not None and self._mouse is not None:
                    self._input_interface.unsubscribe_to_mouse_events(
                        self._mouse, self._mouse_subscription
                    )
        except Exception:
            pass
