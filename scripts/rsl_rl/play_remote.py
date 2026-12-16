"""Small phone-friendly HTTP remote control for a running playback.

The page is served from a random token path.  Commands are latched (tap a
direction once; tap Stop to clear), which is more reliable on a touch screen
than the desktop keyboard controller's press-and-hold semantics.
"""

from __future__ import annotations

import json
import math
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


PAGE_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
  <meta name="theme-color" content="#0d1318">
  <title>轮腿 V2 · 手机控制</title>
  <style>
    :root { color-scheme: dark; }
    * { box-sizing: border-box; }
    html, body { margin: 0; min-height: 100%; background: #0d1318; color: #e7eef4; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      padding: 14px 12px 22px;
      -webkit-tap-highlight-color: transparent;
      user-select: none;
    }
    header { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 2px 6px 12px; }
    .eyebrow { color: #7fa8bd; font-size: 11px; letter-spacing: .12em; }
    h1 { margin: 2px 0 0; font-size: 23px; letter-spacing: .02em; }
    .conn { font-size: 12px; border-radius: 999px; padding: 6px 10px; background: #26333d; color: #a9bdcb; white-space: nowrap; }
    .conn.online { background: #103e32; color: #79f0c2; }
    .conn.offline { background: #4b1e25; color: #ffadba; }
    .status { display: flex; flex-direction: column; align-items: flex-end; gap: 5px; }
    .fps { font-size: 11px; border-radius: 999px; padding: 4px 9px; background: #17232c; color: #9fb6c5; white-space: nowrap; font-variant-numeric: tabular-nums; }
    .card { background: #151f27; border: 1px solid #253642; border-radius: 16px; padding: 12px; margin-bottom: 12px; }
    .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 10px; }
    .metric { background: #10181e; border-radius: 10px; padding: 8px 10px; min-width: 0; }
    .label { color: #7d98aa; font-size: 11px; margin-bottom: 3px; }
    .value { font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; }
    .value small { font-size: 11px; color: #8fa9b8; font-weight: 600; margin-left: 3px; }
    .pad { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 14px 2px; }
    button {
      border: 0; border-radius: 16px; padding: 16px 8px 13px; min-height: 76px;
      background: #1d2b35; color: #e7eef4; font: inherit; font-weight: 700;
      display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 4px;
      touch-action: manipulation; -webkit-user-select: none; user-select: none;
      box-shadow: inset 0 0 0 1px #2d4250;
    }
    button:active { transform: translateY(1px); filter: brightness(1.18); }
    button small { font-size: 12px; color: #a8bdca; font-weight: 600; }
    button.active { background: #0a6077; box-shadow: inset 0 0 0 2px #63e8ff, 0 0 18px rgba(52, 210, 255, .28); }
    button.stop { background: #63202a; box-shadow: inset 0 0 0 1px #9b3a46; }
    button.stop:active { background: #7e2937; }
    button.stop small { color: #ffc5ce; }
    .spacer { visibility: hidden; }
    .height { display: grid; grid-template-columns: 1fr 1.1fr 1fr; gap: 10px; align-items: stretch; margin: 12px 2px; }
    .height button { min-height: 62px; font-size: 15px; }
    .height-center { display: flex; flex-direction: column; align-items: center; justify-content: center; background: #10181e; border-radius: 12px; padding: 5px; }
    .height-center .value { font-size: 17px; }
    button.reset { display: block; width: calc(100% - 4px); margin: 10px 2px 0; min-height: 54px; font-size: 16px; background: #1b2b34; }
    button.restart { background: #65261d; box-shadow: inset 0 0 0 1px #a8503d; }
    .plot-head { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; margin: 0 2px 6px; }
    .plot-legend { display: flex; align-items: center; gap: 4px; color: #7d98aa; font-size: 11px; white-space: nowrap; }
    .plot-legend .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-left: 5px; }
    .plot-legend .dot.start { background: #4ee0a0; }
    .plot-legend .dot.end { background: #ff5c6c; }
    .plot-legend .arrow-glyph { color: #ffd166; font-weight: 700; margin-left: 5px; }
    canvas#xyplot { display: block; width: 100%; height: 230px; background: #10181e; border-radius: 10px; }
    footer { color: #91a7b6; font-size: 12px; line-height: 1.55; padding: 14px 8px 0; }
    footer b { color: #d7e6ef; }
    @media (max-width: 380px) {
      h1 { font-size: 20px; }
      button { min-height: 68px; padding: 12px 6px; }
      .value { font-size: 16px; }
    }
  </style>
</head>
<body>
  <header>
    <div>
      <div class="eyebrow">WHEEL-LEGGED V2</div>
      <h1>手机遥控</h1>
    </div>
    <div class="status">
      <div id="conn" class="conn offline">连接中…</div>
      <div id="fps" class="fps">刷新率 — FPS</div>
    </div>
  </header>

  <section class="card">
    <div class="grid">
      <div class="metric"><div class="label">前进命令 vx</div><div class="value"><span id="cmd_vx">—</span><small>m/s</small></div></div>
      <div class="metric"><div class="label">实际前进 vx</div><div class="value"><span id="act_vx">—</span><small>m/s</small></div></div>
      <div class="metric"><div class="label">转向命令 wz</div><div class="value"><span id="cmd_wz">—</span><small>rad/s</small></div></div>
      <div class="metric"><div class="label">实际转向 wz</div><div class="value"><span id="act_wz">—</span><small>rad/s</small></div></div>
      <div class="metric"><div class="label">高度命令</div><div class="value"><span id="cmd_height">—</span><small>m</small></div></div>
      <div class="metric"><div class="label">实际高度</div><div class="value"><span id="act_height">—</span><small>m</small></div></div>
      <div class="metric"><div class="label">左轮转速</div><div class="value"><span id="wheel_l">—</span><small>rad/s</small></div></div>
      <div class="metric"><div class="label">右轮转速</div><div class="value"><span id="wheel_r">—</span><small>rad/s</small></div></div>
    </div>
    <div class="label" style="margin:10px 2px 0">世界坐标 x / y：<span id="act_pos">—</span></div>
  </section>

  <section class="card" aria-label="实际移动轨迹">
    <div class="plot-head">
      <div class="label">实际移动轨迹 (XY, m)</div>
      <div class="plot-legend"><span class="dot start"></span>起点<span class="dot end"></span>当前<span class="arrow-glyph">➤</span>车头</div>
    </div>
    <canvas id="xyplot" aria-label="机器人实际 XY 轨迹"></canvas>
  </section>

  <section class="pad" aria-label="移动控制">
    <div class="spacer"></div>
    <button type="button" data-action="forward">▲<small>前进</small></button>
    <div class="spacer"></div>
    <button type="button" data-action="left">◀<small>左转</small></button>
    <button type="button" data-action="stop" class="stop">■<small>停止</small></button>
    <button type="button" data-action="right">▶<small>右转</small></button>
    <div class="spacer"></div>
    <button type="button" data-action="backward">▼<small>后退</small></button>
    <div class="spacer"></div>
  </section>

  <section class="height" aria-label="高度控制">
    <button type="button" data-action="height_down">降低高度</button>
    <div class="height-center"><div class="label">高度命令</div><div class="value"><span id="height_center">—</span><small>m</small></div></div>
    <button type="button" data-action="height_up">升高高度</button>
  </section>
  <button type="button" class="reset" data-action="reset">复位（速度归零 + 默认高度）</button>
  <button type="button" class="reset restart" data-action="restart">重启回放（回到初始位姿）</button>

  <footer>
    <b>点按</b>方向键会设置并保持命令，可同时点「前进」和「左转」；点 <b>停止</b> 让前进和转向归零。
    高度每次改变 0.01 m，限制在训练范围。实际速度仍受当前策略的跟踪精度限制。
    <b>重启回放</b>会重新开始本局并清空轨迹；复位只清零速度和默认高度。
    黄色箭头表示车头当前朝向。
  </footer>

  <script>
    (function () {
      const base = window.location.pathname.endsWith('/') ? window.location.pathname : window.location.pathname + '/';
      const api = base + 'api/';
      const $ = (id) => document.getElementById(id);
      const conn = $('conn');
      const buttons = Array.from(document.querySelectorAll('button[data-action]'));
      const updateTimes = [];
      let polling = false;
      let trailPolling = false;
      let trail = [];
      let trailGeneration = null;
      let sseConnected = false;
      let fallbackStarted = false;
      let currentPose = null;
      let drawScheduled = false;

      function fmt(value, digits) {
        if (value === null || value === undefined) return '—';
        const n = Number(value);
        if (!Number.isFinite(n)) return '—';
        const sign = n > 0 ? '+' : '';
        return sign + n.toFixed(digits);
      }
      function setConn(ok) {
        conn.textContent = ok ? '在线' : '离线';
        conn.classList.toggle('online', ok);
        conn.classList.toggle('offline', !ok);
      }
      function setActive(action, active) {
        buttons.forEach((b) => { if (b.dataset.action === action) b.classList.toggle('active', active); });
      }
      function render(payload) {
        const state = payload && payload.state ? payload.state : payload;
        if (!state || !state.command) return;
        updateTimes.push(performance.now());
        const c = state.command || {};
        const t = state.telemetry || {};
        $('cmd_vx').textContent = fmt(c.vx, 2);
        $('act_vx').textContent = fmt(t.vx, 2);
        $('cmd_wz').textContent = fmt(c.wz, 2);
        $('act_wz').textContent = fmt(t.wz, 2);
        $('cmd_height').textContent = fmt(c.height, 3);
        $('act_height').textContent = fmt(t.z, 3);
        $('height_center').textContent = fmt(c.height, 3);
        $('wheel_l').textContent = fmt(t.wheel_left, 1);
        $('wheel_r').textContent = fmt(t.wheel_right, 1);
        $('act_pos').textContent = t.x !== null && t.x !== undefined && t.y !== null && t.y !== undefined
          ? fmt(t.x, 2) + ' / ' + fmt(t.y, 2) : '—';
        if (
          t.x !== null && t.x !== undefined &&
          t.y !== null && t.y !== undefined &&
          t.yaw !== null && t.yaw !== undefined
        ) {
          const px = Number(t.x);
          const py = Number(t.y);
          const pyaw = Number(t.yaw);
          if (Number.isFinite(px) && Number.isFinite(py) && Number.isFinite(pyaw)) {
            currentPose = { x: px, y: py, yaw: pyaw };
            scheduleDraw();
          }
        }
        setActive('forward', Number(c.vx) > 0.02);
        setActive('backward', Number(c.vx) < -0.02);
        setActive('left', Number(c.wz) > 0.02);
        setActive('right', Number(c.wz) < -0.02);
      }
      async function readJson(response) {
        if (!response.ok) throw new Error('HTTP ' + response.status);
        return await response.json();
      }
      const canvas = $('xyplot');
      const ctx = canvas.getContext('2d');
      let plotWidth = 0;
      let plotHeight = 0;
      let plotDpr = 1;
      function resizePlot() {
        if (!ctx) return;
        const rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        plotDpr = window.devicePixelRatio || 1;
        plotWidth = rect.width;
        plotHeight = rect.height;
        const pixelWidth = Math.round(plotWidth * plotDpr);
        const pixelHeight = Math.round(plotHeight * plotDpr);
        if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
          canvas.width = pixelWidth;
          canvas.height = pixelHeight;
        }
        drawTrail();
      }
      function scheduleDraw() {
        if (drawScheduled) return;
        drawScheduled = true;
        const raf = window.requestAnimationFrame || ((callback) => setTimeout(callback, 16));
        raf(() => {
          drawScheduled = false;
          drawTrail();
        });
      }
      function drawTrail() {
        if (!ctx || !plotWidth || !plotHeight) return;
        ctx.setTransform(plotDpr, 0, 0, plotDpr, 0, 0);
        ctx.clearRect(0, 0, plotWidth, plotHeight);
        ctx.fillStyle = '#10181e';
        ctx.fillRect(0, 0, plotWidth, plotHeight);
        ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
        const valid = [];
        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        for (const p of trail) {
          const px = Number(p[0]);
          const py = Number(p[1]);
          if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
          valid.push([px, py]);
          if (px < minX) minX = px;
          if (px > maxX) maxX = px;
          if (py < minY) minY = py;
          if (py > maxY) maxY = py;
        }
        let pose = null;
        if (currentPose) {
          const px = Number(currentPose.x);
          const py = Number(currentPose.y);
          const pyaw = Number(currentPose.yaw);
          if (Number.isFinite(px) && Number.isFinite(py) && Number.isFinite(pyaw)) {
            pose = { x: px, y: py, yaw: pyaw };
            if (px < minX) minX = px;
            if (px > maxX) maxX = px;
            if (py < minY) minY = py;
            if (py > maxY) maxY = py;
          }
        }
        if (valid.length === 0 && !pose) {
          ctx.fillStyle = '#7d98aa';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText('等待机器人移动…', plotWidth / 2, plotHeight / 2);
          return;
        }
        const pad = 24;
        const plotW = Math.max(1, plotWidth - pad * 2);
        const plotH = Math.max(1, plotHeight - pad * 2);
        const spanX = Math.max(maxX - minX, 0.1);
        const spanY = Math.max(maxY - minY, 0.1);
        const scale = Math.min(plotW / spanX, plotH / spanY);
        const usedW = spanX * scale;
        const usedH = spanY * scale;
        const originX = pad + (plotW - usedW) / 2 - minX * scale;
        const originY = pad + (plotH - usedH) / 2 + maxY * scale;
        const mapX = (x) => originX + x * scale;
        const mapY = (y) => originY - y * scale;

        ctx.strokeStyle = '#21313c';
        ctx.lineWidth = 1;
        for (let i = 0; i <= 4; i++) {
          const gx = pad + (plotW * i) / 4;
          const gy = pad + (plotH * i) / 4;
          ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, pad + plotH); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(pad + plotW, gy); ctx.stroke();
        }

        ctx.fillStyle = '#7d98aa';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText('y ' + minY.toFixed(2) + ' … ' + maxY.toFixed(2), pad, 15);
        ctx.textBaseline = 'top';
        ctx.fillText('x ' + minX.toFixed(2) + ' … ' + maxX.toFixed(2), pad, plotHeight - 16);

        ctx.strokeStyle = '#54d8ff';
        ctx.lineWidth = 2.2;
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        if (valid.length > 0) {
          ctx.beginPath();
          valid.forEach((p, index) => {
            const sx = mapX(p[0]);
            const sy = mapY(p[1]);
            if (index === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          });
          ctx.stroke();
          const first = valid[0];
          ctx.fillStyle = '#4ee0a0';
          ctx.beginPath(); ctx.arc(mapX(first[0]), mapY(first[1]), 4.5, 0, Math.PI * 2); ctx.fill();
        }

        if (pose) {
          const cx = mapX(pose.x);
          const cy = mapY(pose.y);
          const arrowLen = Math.min(26, Math.max(18, Math.min(plotWidth, plotHeight) * 0.08));
          ctx.save();
          ctx.translate(cx, cy);
          ctx.rotate(-pose.yaw);
          ctx.strokeStyle = '#ffd166';
          ctx.fillStyle = '#ffd166';
          ctx.lineWidth = 2.4;
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(0, 0);
          ctx.lineTo(arrowLen, 0);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(arrowLen + 1, 0);
          ctx.lineTo(arrowLen - 8, -5);
          ctx.lineTo(arrowLen - 8, 5);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
          ctx.fillStyle = '#ff5c6c';
          ctx.beginPath(); ctx.arc(cx, cy, 5.0, 0, Math.PI * 2); ctx.fill();
        } else if (valid.length > 0) {
          const last = valid[valid.length - 1];
          ctx.fillStyle = '#ff5c6c';
          ctx.beginPath(); ctx.arc(mapX(last[0]), mapY(last[1]), 5.0, 0, Math.PI * 2); ctx.fill();
        }
      }
      function applyTrajectory(trajectory) {
        if (!trajectory || !Array.isArray(trajectory.points)) return;
        if (trajectory.restart || trailGeneration === null) {
          trail = trajectory.points;
        } else {
          trail = trail.concat(trajectory.points);
        }
        if (trajectory.generation !== null && trajectory.generation !== undefined) {
          trailGeneration = Number(trajectory.generation);
        }
        if (trajectory.restart || trajectory.points.length > 0) {
          resizePlot();
        }
      }
      async function refreshTrail() {
        if (trailPolling || sseConnected) return;
        trailPolling = true;
        try {
          const params = [];
          if (trailGeneration !== null) {
            params.push('since=' + trail.length);
            params.push('gen=' + encodeURIComponent(trailGeneration));
          }
          const suffix = params.length ? '?' + params.join('&') : '';
          const response = await fetch(api + 'trajectory' + suffix, { cache: 'no-store' });
          const payload = await readJson(response);
          applyTrajectory(payload);
        } catch (err) {
          // keep the last path on transient polling errors
        } finally {
          trailPolling = false;
        }
      }
      async function refresh() {
        if (polling || sseConnected) return;
        polling = true;
        try {
          const response = await fetch(api + 'state', { cache: 'no-store' });
          render(await readJson(response));
          setConn(true);
        } catch (err) {
          setConn(false);
        } finally {
          polling = false;
        }
      }
      async function act(action) {
        try {
          const response = await fetch(api + 'action', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: action }),
            cache: 'no-store'
          });
          render(await readJson(response));
          setConn(true);
        } catch (err) {
          setConn(false);
        }
      }
      buttons.forEach((button) => {
        button.addEventListener('click', () => act(button.dataset.action));
      });
      function updateFps() {
        const now = performance.now();
        while (updateTimes.length && now - updateTimes[0] > 2000) updateTimes.shift();
        let fpsValue = 0;
        if (updateTimes.length >= 2) {
          const span = (updateTimes[updateTimes.length - 1] - updateTimes[0]) / 1000;
          if (span > 0.05) fpsValue = (updateTimes.length - 1) / span;
        }
        $('fps').textContent = '刷新率 ' + fpsValue.toFixed(1) + ' FPS';
      }
      setInterval(updateFps, 500);
      window.addEventListener('resize', resizePlot);
      if (window.ResizeObserver) {
        new ResizeObserver(resizePlot).observe(canvas);
      }
      function startFallback() {
        if (fallbackStarted) return;
        fallbackStarted = true;
        setInterval(refresh, 500);
        setInterval(refreshTrail, 1000);
      }
      if (window.EventSource) {
        const stream = new EventSource(api + 'stream');
        stream.onopen = () => {
          sseConnected = true;
          setConn(true);
        };
        stream.onmessage = (event) => {
          try {
            const payload = JSON.parse(event.data);
            render(payload);
            applyTrajectory(payload.trajectory);
            setConn(true);
          } catch (err) {
            // ignore malformed events; EventSource keeps the stream alive
          }
        };
        stream.onerror = () => {
          sseConnected = false;
          setConn(false);
          startFallback();
        };
        refresh();
        refreshTrail();
        setTimeout(() => {
          if (!sseConnected) startFallback();
        }, 5000);
      } else {
        startFallback();
        refresh();
        refreshTrail();
      }
    })();
  </script>
</body>
</html>
"""


def _scalar(value, default=None):
    try:
        if hasattr(value, "item"):
            value = value.item()
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _yaw_from_quat(quat) -> float | None:
    try:
        w, x, y, z = [_scalar(v, 0.0) or 0.0 for v in quat]
    except (TypeError, ValueError):
        return None
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class RemoteControlState:
    """Thread-safe latched command state for one playback environment."""

    def __init__(
        self,
        vx_range: tuple[float, float],
        wz_range: tuple[float, float],
        height_range: tuple[float, float],
        default_height: float,
        height_step: float = 0.01,
    ):
        self.vx_range = (float(vx_range[0]), float(vx_range[1]))
        self.wz_range = (float(wz_range[0]), float(wz_range[1]))
        self.height_range = (float(height_range[0]), float(height_range[1]))
        self.default_height = float(default_height)
        self.height_step = float(abs(height_step))
        self._lock = threading.Lock()
        self._command = {
            "vx": 0.0,
            "wz": 0.0,
            "height": self._clamp(default_height, self.height_range),
        }
        self._telemetry = {
            "x": None,
            "y": None,
            "z": None,
            "vx": None,
            "wz": None,
            "yaw": None,
        }
        self._trajectory: list[list[float]] = []
        self._trajectory_min_distance = 0.03
        self._trajectory_max_points = 2000
        self._trajectory_generation = 0
        self._version = 0
        # Zero-command hold assist: the current V2 observation has no absolute
        # yaw/position, so the policy alone has a small residual drift.  The
        # playback controller closes that loop with the existing vx/wz inputs.
        self._assist_active = False
        self._assist_yaw_ref = 0.0
        self._assist_xy_ref = (0.0, 0.0)
        self._assist_enter_time = 0.0
        self._assist_settled = False
        self._restart_requested = False

    @staticmethod
    def _clamp(value: float, bounds: tuple[float, float]) -> float:
        return max(bounds[0], min(bounds[1], float(value)))

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "command": dict(self._command),
                "telemetry": dict(self._telemetry),
                "ranges": {
                    "vx": list(self.vx_range),
                    "wz": list(self.wz_range),
                    "height": list(self.height_range),
                    "height_step": self.height_step,
                },
                "server_time": time.time(),
                "version": self._version,
            }

    def action(self, name: str) -> dict:
        with self._lock:
            if name == "forward":
                self._command["vx"] = self.vx_range[1]
            elif name == "backward":
                self._command["vx"] = self.vx_range[0]
            elif name == "left":
                self._command["wz"] = self.wz_range[1]
            elif name == "right":
                self._command["wz"] = self.wz_range[0]
            elif name == "stop":
                self._command["vx"] = 0.0
                self._command["wz"] = 0.0
            elif name == "height_up":
                self._command["height"] = self._clamp(
                    self._command["height"] + self.height_step, self.height_range
                )
            elif name == "height_down":
                self._command["height"] = self._clamp(
                    self._command["height"] - self.height_step, self.height_range
                )
            elif name == "reset":
                self._command["vx"] = 0.0
                self._command["wz"] = 0.0
                self._command["height"] = self._clamp(self.default_height, self.height_range)
            elif name == "restart":
                self._command["vx"] = 0.0
                self._command["wz"] = 0.0
                self._command["height"] = self._clamp(self.default_height, self.height_range)
                self._restart_requested = True
                self._assist_active = False
                self._assist_settled = False
            else:
                raise ValueError(f"unknown action: {name}")
            self._version += 1
            return {
                "command": dict(self._command),
                "telemetry": dict(self._telemetry),
                "ranges": {
                    "vx": list(self.vx_range),
                    "wz": list(self.wz_range),
                    "height": list(self.height_range),
                    "height_step": self.height_step,
                },
                "server_time": time.time(),
                "version": self._version,
            }

    def consume_restart(self) -> bool:
        """Take a pending full-playback restart request and clear the live path."""
        with self._lock:
            requested = self._restart_requested
            self._restart_requested = False
            if requested:
                self._trajectory = []
                self._trajectory_generation += 1
            return requested

    def apply_to_env(self, env) -> None:
        """Copy the latched command into the Direct env command tensors."""
        with self._lock:
            vx = self._command["vx"]
            wz = self._command["wz"]
            height = self._command["height"]
        env_unwrapped = env.unwrapped
        robot = getattr(env_unwrapped, "robot", None)
        data = getattr(robot, "data", None)
        assist_vx = 0.0
        assist_wz = 0.0
        if abs(vx) < 1e-9 and abs(wz) < 1e-9 and data is not None:
            try:
                position = data.root_pos_w[0]
                x = _scalar(position[0], 0.0) or 0.0
                y = _scalar(position[1], 0.0) or 0.0
                yaw = _yaw_from_quat(data.root_quat_w[0]) or 0.0
                real_vx = _scalar(data.root_lin_vel_b[0, 0], 0.0) or 0.0
                real_wz = _scalar(data.root_ang_vel_b[0, 2], 0.0) or 0.0
                now = time.monotonic()
                if not self._assist_active:
                    self._assist_active = True
                    self._assist_yaw_ref = yaw
                    self._assist_xy_ref = (x, y)
                    self._assist_enter_time = now
                    self._assist_settled = False
                if not self._assist_settled:
                    if now - self._assist_enter_time >= 0.6:
                        self._assist_settled = True
                    else:
                        # Let the base finish coasting; only hold heading.
                        self._assist_xy_ref = (x, y)
                yaw_error = math.atan2(
                    math.sin(self._assist_yaw_ref - yaw),
                    math.cos(self._assist_yaw_ref - yaw),
                )
                assist_wz = self._clamp(2.0 * yaw_error, (-0.5, 0.5))
                if self._assist_settled:
                    dx = self._assist_xy_ref[0] - x
                    dy = self._assist_xy_ref[1] - y
                    forward_error = dx * math.cos(yaw) + dy * math.sin(yaw)
                    assist_vx = self._clamp(
                        3.0 * forward_error - 0.4 * real_vx, (-0.4, 0.4)
                    )
            except (AttributeError, IndexError, TypeError, ValueError, RuntimeError):
                assist_vx = 0.0
                assist_wz = 0.0
        else:
            self._assist_active = False
            self._assist_settled = False
        command = getattr(env_unwrapped, "command", None)
        if command is not None:
            try:
                command[0, 0] = vx + assist_vx
                command[0, 1] = 0.0
                command[0, 2] = wz + assist_wz
            except (IndexError, TypeError):
                pass
        height_cmd = getattr(env_unwrapped, "height_cmd", None)
        if height_cmd is not None:
            try:
                height_cmd[0] = height
            except (IndexError, TypeError):
                pass

    def update_telemetry(self, env) -> None:
        env_unwrapped = env.unwrapped
        robot = getattr(env_unwrapped, "robot", None)
        data = getattr(robot, "data", None)
        telemetry = {
            "x": None,
            "y": None,
            "z": None,
            "vx": None,
            "wz": None,
            "yaw": None,
            "wheel_left": None,
            "wheel_right": None,
        }
        if data is not None:
            try:
                position = data.root_pos_w[0]
                telemetry.update(
                    x=_scalar(position[0]),
                    y=_scalar(position[1]),
                    z=_scalar(position[2]),
                    vx=_scalar(data.root_lin_vel_b[0, 0]),
                    wz=_scalar(data.root_ang_vel_b[0, 2]),
                    yaw=_yaw_from_quat(data.root_quat_w[0]),
                )
                wheel_ids = getattr(env_unwrapped, "wheel_ids", None)
                if wheel_ids is not None and len(wheel_ids) >= 2:
                    try:
                        telemetry.update(
                            wheel_left=_scalar(data.joint_vel[0, wheel_ids[0]]),
                            wheel_right=_scalar(data.joint_vel[0, wheel_ids[1]]),
                        )
                    except (AttributeError, IndexError, TypeError):
                        pass
            except (AttributeError, IndexError, TypeError):
                pass
        with self._lock:
            self._telemetry = telemetry
            self._version += 1
            x = telemetry.get("x")
            y = telemetry.get("y")
            if x is not None and y is not None:
                last = self._trajectory[-1] if self._trajectory else None
                if last is None or math.hypot(x - last[0], y - last[1]) >= self._trajectory_min_distance:
                    self._trajectory.append([x, y])
                    if len(self._trajectory) > self._trajectory_max_points:
                        self._trajectory = self._trajectory[::2]
                        self._trajectory_generation += 1

    def trajectory_snapshot(
        self,
        since: int | None = None,
        generation: int | None = None,
    ) -> dict:
        with self._lock:
            total = len(self._trajectory)
            restart = (
                since is None
                or generation is None
                or generation != self._trajectory_generation
                or since < 0
                or since > total
            )
            if restart:
                points = [list(point) for point in self._trajectory]
            else:
                points = [list(point) for point in self._trajectory[since:]]
            return {
                "points": points,
                "count": total,
                "restart": restart,
                "generation": self._trajectory_generation,
            }


class _RemoteHandler(BaseHTTPRequestHandler):
    server_version = "WheelLeggedRemote/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # noqa: A003 - silence polling logs
        return

    def _token_path(self) -> str:
        return "/" + self.server.control_token  # type: ignore[attr-defined]

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _stream_updates(self) -> None:
        """Server-Sent Events stream for low-latency phone feedback."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        state = self.server.control_state  # type: ignore[attr-defined]
        stop_event = getattr(self.server, "control_stop_event", None)
        last_version = None
        last_count = None
        last_generation = None
        last_send = time.monotonic()
        try:
            while stop_event is None or not stop_event.is_set():
                snapshot = state.snapshot()
                version = snapshot.get("version")
                if version != last_version:
                    trajectory = state.trajectory_snapshot(last_count, last_generation)
                    payload = {
                        "type": "update",
                        "state": snapshot,
                        "trajectory": trajectory,
                    }
                    self.wfile.write(
                        b"data: "
                        + json.dumps(payload, ensure_ascii=False).encode("utf-8")
                        + b"\n\n"
                    )
                    self.wfile.flush()
                    last_version = version
                    last_count = trajectory["count"]
                    last_generation = trajectory["generation"]
                    last_send = time.monotonic()
                elif time.monotonic() - last_send > 1.0:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    last_send = time.monotonic()
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        token_path = self._token_path()
        if path in (token_path, token_path + "/"):
            self._send(200, PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == token_path + "/api/stream":
            self._stream_updates()
        elif path == token_path + "/api/trajectory":
            def query_int(name: str):
                values = query.get(name)
                if not values:
                    return None
                try:
                    return int(values[0])
                except (TypeError, ValueError):
                    return None

            self._json(
                200,
                {
                    "ok": True,
                    **self.server.control_state.trajectory_snapshot(  # type: ignore[attr-defined]
                        since=query_int("since"),
                        generation=query_int("gen"),
                    ),
                },
            )
        elif path == token_path + "/api/state":
            self._json(200, {"ok": True, "state": self.server.control_state.snapshot()})  # type: ignore[attr-defined]
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        token_path = self._token_path()
        if path != token_path + "/api/action":
            self._json(404, {"ok": False, "error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 4096:
            self._json(400, {"ok": False, "error": "invalid body size"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            action = str(payload.get("action", ""))
            state = self.server.control_state.action(action)  # type: ignore[attr-defined]
            self._json(200, {"ok": True, "state": state})
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._json(400, {"ok": False, "error": "invalid json"})
        except ValueError as exc:
            self._json(400, {"ok": False, "error": str(exc)})
        except Exception:
            self._json(500, {"ok": False, "error": "internal error"})


class RemoteControlServer:
    """Background HTTP server exposing the remote page and API."""

    def __init__(
        self,
        state: RemoteControlState,
        host: str = "0.0.0.0",
        port: int = 8765,
        token: str | None = None,
    ):
        self.state = state
        self.host = host
        self.token = token or secrets.token_urlsafe(18)
        self._httpd = ThreadingHTTPServer((host, int(port)), _RemoteHandler)
        self._httpd.daemon_threads = True
        self._httpd.control_state = state  # type: ignore[attr-defined]
        self._httpd.control_token = self.token  # type: ignore[attr-defined]
        self._stop_event = threading.Event()
        self._httpd.control_stop_event = self._stop_event  # type: ignore[attr-defined]
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="wheel-legged-remote-control",
            daemon=True,
        )

    @property
    def local_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/{self.token}/"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)
