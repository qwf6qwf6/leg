# wheel_legged_v2_flat — 气弹簧版训练权重

这是自研轮腿 **V2**（`wheel_legged_v2`）的最终训练权重。V2 在 V1 相同的
URDF/USD 几何和惯量上，增加了按新车固件 `vmc.c` 的 350 N/腿气弹簧支撑，
并在 25 维观测之后追加 base 线速度和实际高度，共 29 维观测。

## 文件与身份

| 项目 | 值 |
| --- | --- |
| 权重 | `model_6000.pt`（训练到 iteration 6000） |
| 训练配置 | `params/env.yaml`、`params/agent.yaml` |
| 评测数据 | `eval_metrics.json`（无头固定指令评测） |
| profile | `wheel_legged_v2` |
| 模型指纹 | `e7145793d2620c7b766f120c159c58f925040789df2eb9aa6790e77636b9eb16` |
| 训练任务 | `Robotics-WheelLegged-V2-Flat-v0` |
| 回放任务 | `Robotics-WheelLegged-V2-Flat-Play-v0` |
| 机器人 | 4 髋 + 2 轮，气弹簧 `L_spring_slide`/`R_spring_slide`，350 N/腿 |
| 动作 / 观测 | 6 维 / 29 维 |

模型资产与 V1 的 URDF/MJCF/USD 相同；V2 的物理差异来自清单 `spring` 段
（350 N/腿恒力）和训练环境中的 spring 执行器；观测差异来自清单
`observation` 段的 `base_lin_vel`、`base_height`。这些字段都进入 profile
指纹，因此本权重不能加载到 V1 任务，V1 权重也不能加载到 V2 任务。

## 训练概况

- 1024 并行环境，`headless`，`seed=101`，无界面训练；最终迭代 **6000**。
- 使用从零开始的 V2 训练（V1 没有气弹簧，V1 的 25 维权重不能直接用于 V2）。
- 指令课程按 48000 个环境步从 0.3 线性升至满幅，约在 iteration 2000 达到
  满幅；最终训练阶段在满幅指令下运行。
- 训练过程受到本机会话重启影响，分多次从最近的 checkpoint 续跑；最终阶段
  从 `model_4000.pt` 续跑到 6000，并将保存间隔临时改为每 100 轮，避免
  再次中断时损失过多迭代。续训使用 `set_training_progress` 锚定课程进度，
  不会把指令课程重置回 `scale_init`。
- 最终阶段（iteration 4001–6000）的末轮统计：平均总奖励 **3578.50**，
  平均回合长度 **999.00 / 999**，总 timesteps 49,152,000。
- 最终训练 run：`logs/rsl_rl/wheel_legged_flat/2026-12-16_00-49-31/`；
  日志：`isaac51/train_wheel_legged_v2_resume4.log`。

## 无头固定指令评测

评测工具：`tools/validation/eval_policy_metrics.py`；16 环境（每个场景 2 个），
先 150 步零指令站稳，再 400 步固定指令；高度指令 0.22 m：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
  "$HOME/桌面/leg/isaac51/venv/bin/python" \
  tools/validation/eval_policy_metrics.py --profile wheel_legged_v2 \
  --checkpoint pretrained/wheel_legged_v2_flat/model_6000.pt \
  --num_envs_per_scenario 2 --stand_steps 150 --command_steps 400 \
  --height-command 0.22 --headless --output /tmp/wl_eval_v2_final.json
```

结果：站稳阶段 **0 摔倒**，8 个指令场景均为 **0 摔倒**。

| 场景 | 指令 vx/wz | 实测 vx | 实测 wz | 高度均值 | 最大倾角 | 摔倒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| forward_0.6 | +0.60 / 0.00 | 0.144 | -0.159 | 0.218 | 0.257 | 0 |
| backward_0.6 | -0.60 / 0.00 | -0.117 | 0.026 | 0.206 | 0.519 | 0 |
| turn_left_1.0 | 0.00 / +1.00 | 0.021 | 0.507 | 0.217 | 0.239 | 0 |
| turn_right_1.0 | 0.00 / -1.00 | 0.055 | -0.670 | 0.196 | 0.348 | 0 |
| forward_turn | +0.60 / +0.80 | 0.064 | 0.501 | 0.217 | 0.243 | 0 |
| backward_turn | -0.60 / -0.80 | 0.033 | -0.534 | 0.194 | 0.295 | 0 |
| forward_0.8 | +0.80 / 0.00 | 0.153 | -0.180 | 0.217 | 0.284 | 0 |
| turn_left_1.2 | 0.00 / +1.20 | 0.033 | 0.534 | 0.217 | 0.235 | 0 |

与 V1 基线的对比（同一 8 场景、同一绝对误差计算方式；V1 高度指令为 0.20 m）：

| 权重 | 平均 \|vx 误差\| | 平均 \|wz 误差\| | 站定/指令摔倒 |
| --- | ---: | ---: | ---: |
| V1 300 轮短训 | 0.401 | 0.603 | 0 / 0 |
| V1 300→6299 长训 | 0.403 | 0.594 | 0 / 0 |
| V2 中途（iteration 2500，1 环境/200 步） | 0.409 | 0.383 | 0 / 0 |
| **V2 最终（iteration 6000）** | **0.374** | **0.359** | **0 / 0** |

结论：V2 从“能站稳但几乎不移动”变为在所有测试指令下都产生**方向正确的
速度/转向响应**；转向跟踪提升明显（平均角速度误差约 0.36 rad/s），前进/后退
也产生了正向运动。但前进/后退速度只达到指令的约 20–24%（例如指令 0.6 m/s
时实测约 0.14 m/s），转向约 50–67%，**仍不是充分收敛的完美跟踪器**。
这版权重适合作为可切换的气弹簧基线策略；后续可继续调奖励权重、延长训练
并做 sim2sim 验证。

## 回放与防错

回放（无窗口）：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
  "$HOME/桌面/leg/isaac51/venv/bin/python" -u scripts/rsl_rl/play_compat.py \
  --task Robotics-WheelLegged-V2-Flat-Play-v0 --num_envs 1 --headless \
  --max_steps 50 --checkpoint pretrained/wheel_legged_v2_flat/model_6000.pt
```

图形界面手动键盘控制（带窗口，关掉窗口后退出）：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
  "$HOME/桌面/leg/isaac51/venv/bin/python" -u scripts/rsl_rl/play_compat.py \
  --task Robotics-WheelLegged-V2-Flat-Play-v0 --num_envs 1 --real-time \
  --keyboard --keyboard_episode_length_s 600 \
  --checkpoint pretrained/wheel_legged_v2_flat/model_6000.pt
```

先点击 Isaac Sim 窗口使其获得键盘焦点，然后：

- `W` / `S`：前进 / 后退；`A` / `D`：左转 / 右转。
- `Z` / `X`：升高 / 降低高度；`L`：清零速度并回到默认高度。
- 松开 `W/S/A/D` 速度归零；松开 `Z/X` 时高度保持。
- 本模型只接受训练范围内的命令：`W/S` 对应 `vx=±0.8 m/s`，`A/D` 对应
  `wz=±1.2 rad/s`，`Z/X` 的高度限制为 `0.20–0.24 m`；`Q` 跳跃不适用于
  wheel_legged。实际速度/转向跟踪精度见上面的评测表（不是满幅跟踪）。

手动模式会自动记录机器人**实际 base 运动轨迹**（不是指令轨迹）：

- CSV 路径：`logs/play_trajectories/wheel_legged_v2_<启动时间>.csv`，约每
  0.02 s 一行；
- 列包含 `step/time_s/episode/is_reset/x_m/y_m/z_m/roll_rad/pitch_rad/yaw_rad`，
  以及命令 `cmd_vx_mps/cmd_wz_radps/cmd_height_m` 和实际
  `actual_vx_mps/actual_wz_radps`；
- 关闭回放窗口时会生成同名 `.png`：左边是 XY 实际轨迹（起点、终点和
  reset 点），右边是 base 实际高度-时间曲线；
- 带窗口手动回放时，Isaac Sim 视口地面还会**实时画出实际轨迹**：青色球点
  是轨迹点，橙色球是起点；无需等关闭窗口即可看到路径增长（headless 不显示）；
- 键盘手动回放默认开启轨迹记录；加 `--no_trajectory` 可关闭。非键盘回放
  可以用 `--record_trajectory` 显式开启，`--trajectory_output <csv路径>`
  指定输出文件。

### 手机网页遥控

手动回放可以不开键盘，改用手机浏览器点按控制：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
  "$HOME/桌面/leg/isaac51/venv/bin/python" -u scripts/rsl_rl/play_compat.py \
  --task Robotics-WheelLegged-V2-Flat-Play-v0 --num_envs 1 --real-time \
  --remote_control --remote_port 8765 --keyboard_episode_length_s 600 \
  --checkpoint pretrained/wheel_legged_v2_flat/model_6000.pt
```

启动后日志会打印形如 `http://127.0.0.1:8765/<token>/` 的页面地址。手机要
访问时，需要把这个端口暴露到手机能到达的网络（例如 localtunnel）；页面
地址里的随机 token 是控制凭据，不要公开分享。手机页面是**点按保持**式：
点「前进/后退/左转/右转」设置并保持命令，可同时前进和转向；点「停止」
让速度和转向归零；高度按钮每次改变 0.01 m；「复位」同时归零速度和高度。
页面会同时显示命令值和实际 base 速度，便于判断跟踪效果。
页面中间还会用简单的 XY 曲线显示实际移动轨迹（绿色点为起点、红色点为
当前点），刷新页面后会从服务端重新获取本轮回放的轨迹。
页面通过 SSE（`/api/stream`）实时推送命令、实际速度和增量轨迹，不再以
固定 0.5/1 秒轮询为主；连接失败或浏览器不支持 SSE 时自动回退到轮询。实际
更新频率受仿真步进和隧道延迟限制。

如果使用 localtunnel，首次用浏览器访问会看到 “Tunnel website ahead!”
提示，按页面要求输入上面显示的主机 IP 即可（每个客户端公网 IP 约 7 天
需要确认一次）。客户端处于同一 Wi-Fi 时，也可以直接用
`http://<电脑局域网IP>:8765/<token>/` 访问，不需要隧道。窗口关闭后该
临时链接即失效；手机远程模式同样会自动记录 CSV 并在视口画出实时轨迹。

请保持 `model_6000.pt` 与 `params/` 在同一目录下；checkpoint guard 会读取
`params/env.yaml` 的 profile 与模型指纹。单独检查：

```bash
/home/user/桌面/leg/isaac51/venv/bin/python tools/modeling/check_checkpoint.py \
  --task Robotics-WheelLegged-V2-Flat-Play-v0 \
  --checkpoint pretrained/wheel_legged_v2_flat/model_6000.pt
```

## 已知限制

- 气弹簧按固件当前生效的 350 N/腿常力近似；线性曲线和实车标定仍是后续工作。
- 关节限位 ±3.2 rad、气弹簧行程 ±0.40 m 仍是交付占位值。
- `R_shank`/`R_short1` 的 CAD 惯量/质心异常警告仍在；本版训练沿用源数据。
- 速度跟踪只达到部分效果；前向速度尤其偏保守，实车部署前需要继续
  调奖励、课程和领域随机化。
- 没有 ONNX 导出；Play 的自动导出被当前 2.x 兼容补丁关闭，MuJoCo 也没有
  主动驱动/策略 sim2sim。
- V1 的 300 轮权重仍在 `pretrained/wheel_legged_v1_flat/`，仅用于 V1 链路和
  对照；不应当作能跟踪速度的控制器。

模型包说明见
`source/agent_world/agent_world/assets/robots/wheel_legged/v2/README.md`，
改版、切换、防错和完整验收记录见
[`docs/wheel_legged_model_workflow.md`](../../docs/wheel_legged_model_workflow.md)
与
[`docs/wheel_legged_validation_report.md`](../../docs/wheel_legged_validation_report.md)。
