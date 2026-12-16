"""Record the actual base trajectory of a playback run.

Used by ``play_compat.py`` for manual keyboard playback (and available with
``--record_trajectory`` for any other playback).  The CSV is written while the
policy runs; a top-down XY plot and a height-vs-time plot are written when the
recorder is closed.
"""

from __future__ import annotations

import csv
import math
import os

import numpy as np


FIELDS = [
    "step",
    "time_s",
    "episode",
    "is_reset",
    "x_m",
    "y_m",
    "z_m",
    "roll_rad",
    "pitch_rad",
    "yaw_rad",
    "cmd_vx_mps",
    "cmd_wz_radps",
    "cmd_height_m",
    "actual_vx_mps",
    "actual_wz_radps",
]


def _scalar(value, default=float("nan")):
    """Convert a tensor/scalar to float without requiring torch."""
    try:
        if value is None:
            return default
        if hasattr(value, "item"):
            value = value.item()
        return float(value)
    except (TypeError, ValueError):
        return default


def _quat_wxyz_to_rpy(quat):
    """Isaac Lab root quaternions are (w, x, y, z); return roll, pitch, yaw."""
    try:
        w, x, y, z = [_scalar(v) for v in quat]
    except (TypeError, ValueError):
        return float("nan"), float("nan"), float("nan")
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class PlayTrajectoryRecorder:
    """Collect the base pose/velocity and command values of environment 0.

    Args:
        env: A gymnasium environment (the wrapper is unwrapped internally).
        output_path: Destination CSV path.
        label: Short label used in the plot title and log messages.
    """

    def __init__(self, env, output_path: str, label: str = ""):
        self._env = env.unwrapped
        self.output_path = os.path.abspath(os.path.expanduser(str(output_path)))
        self.label = label or "playback"
        self._step_dt = float(getattr(self._env, "step_dt", 0.02))
        self._sample_count = 0
        self._episode = 0
        self._prev_episode_length = None
        self._closed = False
        self._plot_x = []
        self._plot_y = []
        self._plot_t = []
        self._plot_z = []
        self._plot_reset = []

        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        self._file = open(self.output_path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._writer.writeheader()
        self._file.flush()

    def _episode_state(self, initial: bool) -> tuple[int, bool]:
        """Track episode resets from ``episode_length_buf`` when available."""
        episode_buf = getattr(self._env, "episode_length_buf", None)
        current = None
        if episode_buf is not None:
            try:
                current = int(episode_buf[0].item())
            except (TypeError, ValueError, IndexError):
                current = None

        do_reset = False
        if current is not None:
            if initial:
                self._prev_episode_length = current
            else:
                previous = self._prev_episode_length
                if previous is not None and previous > 0 and current == 0:
                    do_reset = True
                    self._episode += 1
                self._prev_episode_length = current
        return self._episode, do_reset

    def _sample(self, step: int, initial: bool) -> tuple[dict, bool]:
        episode, is_reset = self._episode_state(initial)
        robot = getattr(self._env, "robot", None)
        data = getattr(robot, "data", None)

        x_m = y_m = z_m = float("nan")
        roll = pitch = yaw = float("nan")
        actual_vx = actual_wz = float("nan")
        if data is not None:
            try:
                pos = data.root_pos_w[0]
                x_m = _scalar(pos[0])
                y_m = _scalar(pos[1])
                z_m = _scalar(pos[2])
                roll, pitch, yaw = _quat_wxyz_to_rpy(data.root_quat_w[0])
                actual_vx = _scalar(data.root_lin_vel_b[0, 0])
                actual_wz = _scalar(data.root_ang_vel_b[0, 2])
            except (AttributeError, IndexError, TypeError):
                pass

        cmd_vx = cmd_wz = cmd_height = float("nan")
        command = getattr(self._env, "command", None)
        try:
            if command is not None and command.shape[-1] >= 3:
                cmd_vx = _scalar(command[0, 0])
                cmd_wz = _scalar(command[0, 2])
            else:
                cmd_vx = _scalar(getattr(self._env, "cmd_vx", None)[0])
                cmd_wz = _scalar(getattr(self._env, "cmd_wz", None)[0])
        except (AttributeError, IndexError, TypeError):
            pass
        height_command = getattr(self._env, "height_cmd", None)
        if height_command is None:
            height_command = getattr(self._env, "cmd_height", None)
        if height_command is not None:
            try:
                cmd_height = _scalar(height_command[0])
            except (AttributeError, IndexError, TypeError):
                pass

        row = {
            "step": int(step),
            "time_s": float(step) * self._step_dt,
            "episode": int(episode),
            "is_reset": int(is_reset),
            "x_m": x_m,
            "y_m": y_m,
            "z_m": z_m,
            "roll_rad": roll,
            "pitch_rad": pitch,
            "yaw_rad": yaw,
            "cmd_vx_mps": cmd_vx,
            "cmd_wz_radps": cmd_wz,
            "cmd_height_m": cmd_height,
            "actual_vx_mps": actual_vx,
            "actual_wz_radps": actual_wz,
        }
        return row, is_reset

    def record(self, step: int, initial: bool = False) -> None:
        """Append one sample (the initial pose can be recorded with step=0)."""
        if self._closed:
            return
        row, is_reset = self._sample(step, initial)
        self._writer.writerow(row)
        self._sample_count += 1
        if self._sample_count % 50 == 0:
            self._file.flush()
        self._plot_x.append(row["x_m"])
        self._plot_y.append(row["y_m"])
        self._plot_t.append(row["time_s"])
        self._plot_z.append(row["z_m"])
        self._plot_reset.append(is_reset)

    def _plot(self) -> str | None:
        if not self._plot_x or all(math.isnan(v) for v in self._plot_x):
            return None
        try:
            import matplotlib

            if "matplotlib.pyplot" not in __import__("sys").modules:
                matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover - plotting is optional
            print(f"[WARNING] 轨迹绘图不可用: {exc}")
            return None

        png_path = os.path.splitext(self.output_path)[0] + ".png"
        try:
            fig, (ax_xy, ax_h) = plt.subplots(1, 2, figsize=(12, 5))

            start = 0
            segments = []
            for idx in range(1, len(self._plot_x)):
                if self._plot_reset[idx]:
                    segments.append((start, idx))
                    start = idx
            segments.append((start, len(self._plot_x)))
            for seg_start, seg_end in segments:
                seg_x = self._plot_x[seg_start:seg_end]
                seg_y = self._plot_y[seg_start:seg_end]
                if len(seg_x) >= 2:
                    ax_xy.plot(seg_x, seg_y, linewidth=1.2, color="tab:blue")
                elif len(seg_x) == 1:
                    ax_xy.scatter(seg_x, seg_y, s=12, color="tab:blue")

            if not math.isnan(self._plot_x[0]) and not math.isnan(self._plot_y[0]):
                ax_xy.scatter(
                    [self._plot_x[0]], [self._plot_y[0]], s=60, color="tab:green", label="start"
                )
            if not math.isnan(self._plot_x[-1]) and not math.isnan(self._plot_y[-1]):
                ax_xy.scatter(
                    [self._plot_x[-1]], [self._plot_y[-1]], s=60, color="tab:red", label="end"
                )
            reset_x = [x for x, r in zip(self._plot_x, self._plot_reset) if r]
            reset_y = [y for y, r in zip(self._plot_y, self._plot_reset) if r]
            if reset_x:
                ax_xy.scatter(reset_x, reset_y, marker="x", s=80, color="tab:orange", label="reset")
            ax_xy.set_aspect("equal", adjustable="datalim")
            ax_xy.set_xlabel("x (m)")
            ax_xy.set_ylabel("y (m)")
            ax_xy.set_title("actual base XY path")
            ax_xy.grid(True, alpha=0.3)
            ax_xy.legend(loc="best")

            ax_h.plot(self._plot_t, self._plot_z, linewidth=1.2, color="tab:purple")
            ax_h.set_xlabel("time (s)")
            ax_h.set_ylabel("base height z (m)")
            ax_h.set_title("actual base height")
            ax_h.grid(True, alpha=0.3)

            fig.suptitle(f"{self.label} — {self._sample_count} samples")
            fig.tight_layout()
            fig.savefig(png_path, dpi=160, bbox_inches="tight")
            plt.close(fig)
            return png_path
        except Exception as exc:  # pragma: no cover - plotting is optional
            print(f"[WARNING] 轨迹绘图失败: {exc}")
            try:
                plt.close("all")
            except Exception:
                pass
            return None

    def close(self) -> None:
        """Flush the CSV, optionally write the PNG, and close the file."""
        if self._closed:
            return
        self._closed = True
        try:
            self._file.flush()
        finally:
            self._file.close()
        png_path = self._plot()
        print(
            f"[INFO] 实际运动轨迹已保存: {self.output_path} "
            f"(samples={self._sample_count})"
        )
        if png_path:
            print(f"[INFO] 轨迹图已保存: {png_path}")


class PlayTrajectoryTrail:
    """Draw the actual base XY path as a persistent dot trail in the viewport.

    The trail is implemented with Isaac Lab ``VisualizationMarkers`` (a
    PointInstancer), so it works together with the normal viewport camera and
    does not require an extra window.
    """

    def __init__(
        self,
        env,
        min_distance: float = 0.025,
        max_points: int = 3000,
        floor_z: float = 0.02,
        update_interval: int = 3,
    ):
        self._env = env.unwrapped
        self._min_distance = float(min_distance)
        self._max_points = int(max_points)
        self._floor_z = float(floor_z)
        self._update_interval = max(int(update_interval), 1)
        self._points: list[tuple[float, float, float]] = []
        self._last_xy: tuple[float, float] | None = None
        self._last_render_step: int | None = None
        self._marker = None

        try:
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            cfg = VisualizationMarkersCfg(
                prim_path="/Visuals/play_trajectory_trail",
                markers={
                    "trail": sim_utils.SphereCfg(
                        radius=0.02,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.05, 0.65, 1.0),
                            emissive_color=(0.0, 0.12, 0.22),
                            metallic=0.0,
                            roughness=0.25,
                        ),
                    ),
                    "start": sim_utils.SphereCfg(
                        radius=0.045,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(1.0, 0.45, 0.0),
                            emissive_color=(0.30, 0.08, 0.0),
                            metallic=0.0,
                            roughness=0.3,
                        ),
                    ),
                },
            )
            self._marker = VisualizationMarkers(cfg)
        except Exception as exc:
            print(f"[WARNING] 实时轨迹显示不可用: {exc}")
            self._marker = None

    @property
    def ready(self) -> bool:
        return self._marker is not None

    def _robot_xy(self) -> tuple[float, float] | None:
        robot = getattr(self._env, "robot", None)
        data = getattr(robot, "data", None)
        if data is None:
            return None
        try:
            return float(data.root_pos_w[0, 0].item()), float(data.root_pos_w[0, 1].item())
        except (AttributeError, IndexError, TypeError):
            return None

    def _render(self) -> None:
        if self._marker is None or not self._points:
            return
        pts = np.asarray(self._points, dtype=np.float32)
        orientations = np.zeros((pts.shape[0], 4), dtype=np.float32)
        orientations[:, 0] = 1.0
        scales = np.ones((pts.shape[0], 3), dtype=np.float32)
        marker_indices = np.zeros(pts.shape[0], dtype=np.int32)
        marker_indices[0] = 1  # the first point is the orange start marker
        self._marker.visualize(
            translations=pts,
            orientations=orientations,
            scales=scales,
            marker_indices=marker_indices,
        )

    def update(self, step: int, force: bool = False) -> None:
        """Append the current base position if it moved enough and redraw."""
        if self._marker is None:
            return
        xy = self._robot_xy()
        if xy is None:
            return
        x, y = xy
        new_point = False
        if self._last_xy is None:
            new_point = True
        elif math.hypot(x - self._last_xy[0], y - self._last_xy[1]) >= self._min_distance:
            new_point = True
        if new_point:
            self._points.append((x, y, self._floor_z))
            self._last_xy = (x, y)
            if len(self._points) > self._max_points:
                self._points = self._points[::2]

        due = (
            self._last_render_step is None
            or force
            or (new_point and step - self._last_render_step >= self._update_interval)
        )
        if due:
            self._render()
            self._last_render_step = step

    def reset(self) -> None:
        """Start a fresh viewport trail for a manually restarted episode."""
        self._points = []
        self._last_xy = None
        self._last_render_step = None
