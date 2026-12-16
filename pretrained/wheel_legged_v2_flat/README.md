# wheel_legged_v2_flat — 气弹簧版训练权重

这是自研轮腿 **V2**（`wheel_legged_v2`）的当前最终训练权重。V2 在 V1 相同的
URDF/USD 几何和惯量上，增加了按新车固件 `vmc.c` 的 350 N/腿气弹簧支撑，
并在 25 维观测之后追加 base 线速度和实际高度，共 29 维观测。

## 文件与身份

| 项目 | 值 |
| --- | --- |
| 当前权重 | `model_10000.pt`（零指令自转修复后） |
| 上一阶段 | `model_8000.pt`（站立/移动细调） |
| 历史基线 | `model_6000.pt`（初始 6000 轮） |
| 训练配置 | `params/env.yaml`、`params/agent.yaml` |
| 评测数据 | `eval_metrics.json`（model_10000）、`eval_metrics_model_9000_yaw_hold.json`、`eval_metrics_model_8000_yaw_baseline.json`、`eval_metrics_model_6000_baseline.json` |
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

## 最新状态：零指令自转修复（model_10000）

- 用户在线测试发现 `model_8000` 在零指令时仍缓慢自转：实时约
  **1.2°/s**，20 s 无头评测净偏航均值 **51.54°**；XY 净漂移为 0.122 m。
  原因是 V2 的 29 维观测不含绝对 yaw/XY，仅靠瞬时速度奖励无法闭住累计
  朝向/位置误差。之前 5.8 的站立指标只看了平均速度和 XY 位移，漏掉了净
  偏航。
- 后续两轮 fine-tune（均从上一阶段续训 1000 轮，1024 环境、headless、
  seed 101、`save_interval=100`）：
  1. `2026-12-16_08-28-45_v2_yaw_hold_ft` 到 **model_9000**：加入
     `rew_yaw_hold`（零偏航指令时按初次进入该状态的 yaw 惩罚航向误差），
     并把 `rew_stand_wz` 从 -0.5 加强到 -1.0；净偏航降到 **15.97°**，但
     XY 净漂移恶化到 **0.730 m**（靠前进运动修正偏航的副作用）。
  2. `2026-12-16_08-49-49_v2_xy_hold_ft` 到 **model_10000**：再加入
     `rew_stand_xy_pose`（零前进指令时保持进入该状态的 XY 位置）。纯策略
     20 s 零指令结果：净偏航 **16.57°**、XY 净漂移 **0.681 m**、平均
     `|vx|=0.0329`、`|wz|=0.0348`；移动阶段 `|vx_err|=0.319`、
     `|wz_err|=0.210`（比 `model_8000` 的 0.378/0.299 有改善），0 摔倒。
     这两个保持奖励的参考量不在 policy 观测中，所以只能作为训练正则，
     不能保证纯策略绝对不漂移。
- **手机/遥控回放** 另加零指令保持辅助（`RemoteControlState.apply_to_env`）：
  当 vx/wz 命令都为 0 时，用当前 `vx/wz` 指令输入闭环修正 yaw 和（停稳后）
  XY；用户给前进/转向指令时辅助立即退出。实时测试 `model_10000`：
  启动后 14 s 零指令净偏航 **0.03°**、净 XY 漂移 **0.0015 m**；指令 0.8
  前进 4 s 后实际 `vx≈+0.125 m/s`，转向 1.2 后实际 `wz≈+1.56 rad/s`，
  yaw 保持辅助在停止后约 0.5 s 内把净偏航控制在 1° 以下。注意，带辅助
  的“原地”是控制层结果，不是 `model_10000` 单独的开环能力。
- 停止后再零指令 10 s 实测净偏航约 -0.4°，但 XY 仍有约 0.13 m 的残余
  滑动（位置辅助对速度响应偏慢）；14 s 启动静止测试中的 XY 漂移为
  0.0015 m。
- 当前 `model_10000` 的纯策略 20 s 零指令仍有残余慢漂移和约 16° 自转；
  若要求模型自身绝对静止，需要下一代模型把 yaw/XY 参考加入观测（会改变
  模型指纹）或换更可靠的朝向估计。

## 训练概况（第一阶段到 model_8000）

- 初始阶段：1024 并行环境、`headless`、`seed=101`，从零训练到 iteration
  **6000**；该阶段权重 `model_6000.pt` 保留为下方细调的基线。
- 使用从零开始的 V2 训练（V1 没有气弹簧，V1 的 25 维权重不能直接用于 V2）。
- 指令课程按 48000 个环境步从 0.3 线性升至满幅，约在 iteration 2000 达到
  满幅；后续训练在满幅指令下运行。
- 初始训练过程受到本机会话重启影响，分多次从最近的 checkpoint 续跑；最终
  阶段从 `model_4000.pt` 续跑到 6000，并将保存间隔临时改为每 100 轮。
  续训使用 `set_training_progress` 锚定课程进度，不会把指令课程重置回
  `scale_init`。初始阶段末轮平均总奖励 **3578.50**、平均回合长度
  **999.00 / 999**。
- 站立/移动细调：从 `model_6000.pt` 用 `--resume_training` 续训
  **2000** 轮，最终迭代 **8000**。细调 run：
  `logs/rsl_rl/wheel_legged_flat/2026-12-16_02-46-15_v2_stand_move_ft/`，
  最终权重 `model_8000.pt`；末轮平均总奖励 **3514.15**、平均回合长度
  **989.88 / 999**，总 timesteps 49,152,000。奖励函数在细调时加入了站立
  与平方误差项，因此该奖励数值与初始阶段不可直接横比。
- 细调沿用现有 PPO 网络、优化器续训设置、观测和动作布局，只改变训练时的
  指令采样与奖励；模型指纹保持不变。

## 站立/移动细调策略（参考华南虎）

华南虎 V14 flat 使用约 10% 站立指令采样、5–15 s 指令重采样、零指令附近
的 `stand_still` 速度惩罚，以及 exp + 平方速度误差跟踪。本次 V2 训练任务
（仅 V2 训练任务；V1 训练和所有 Play 配置保持原行为）采用 `WheelLeggedFlatFineTuneEnvCfg`：

| 项目 | 本次取值 | 作用 |
| --- | --- | --- |
| 站立指令比例 | 0.2 | 每次采样有 20% 环境把 `vx`、`wz` 同时置零（高度仍随机），用于学习原地站立 |
| 指令重采样 | 5–15 s 随机 | 训练期在 episode 内切换站立/移动指令，覆盖起步和停下 |
| 站立线性惩罚 | `-1.0 * (|vx|+|vy|)` | 当 `|cmd_vx| < 0.1` 时惩罚残余线速度 |
| 站立偏航惩罚 | `-0.5 * |wz|` | 当 `|cmd_wz| < 0.1` 时惩罚残余转向 |
| 平方误差跟踪 | `-1.0 * (vx-cmd_vx)^2`、`-1.0 * (wz-cmd_wz)^2` | 与原有 exp 跟踪叠加，增强零误差附近的跟踪 |

实现位于 `source/agent_tasks/agent_tasks/direct/wheel_legged/env.py` 与
`env_cfg.py`；任务注册表只为 `wheel_legged_v2` 的训练任务选择该配置，
`Robotics-WheelLegged-V2-Flat-Play-v0` 仍用全幅指令和固定 episode 命令。
本次没有改 PPO 学习率、网络或 obs/action 维度。

## model_8000 阶段：无头站立与固定指令评测

评测工具：`tools/validation/eval_policy_metrics.py`；16 环境（每个场景 2 个），
先 **1000 步（20 s）零指令**，再 400 步固定指令；高度指令 0.22 m。为避免
20 s 的训练 episode 超时把位置重置，评测期间临时延长 `episode_length_s` 到
覆盖整个评测；本组结果中物理摔倒和超时均为 0。基线 `model_6000` 与新权重
`model_8000` 使用同一协议重跑：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
  "$HOME/桌面/leg/isaac51/venv/bin/python" \
  tools/validation/eval_policy_metrics.py --profile wheel_legged_v2 \
  --checkpoint pretrained/wheel_legged_v2_flat/model_8000.pt \
  --num_envs_per_scenario 2 --stand_steps 1000 --command_steps 400 \
  --height-command 0.22 --headless \
  --output /home/user/桌面/leg/isaac51/eval_v2_model_8000_stand1000_clean.json
```

`model_8000` 的 8 个指令场景（实测单位 m/s、rad/s；均 0 摔倒）：

| 场景 | 指令 vx/wz | 实测 vx | 实测 wz | 高度均值 | 最大倾角 |
| --- | --- | ---: | ---: | ---: | ---: |
| forward_0.6 | +0.60 / 0.00 | +0.097 | -0.076 | 0.218 | 0.243 |
| backward_0.6 | -0.60 / 0.00 | -0.135 | +0.017 | 0.210 | 0.515 |
| turn_left_1.0 | 0.00 / +1.00 | -0.065 | +0.509 | 0.216 | 0.250 |
| turn_right_1.0 | 0.00 / -1.00 | +0.061 | -0.844 | 0.221 | 0.296 |
| forward_turn | +0.60 / +0.80 | +0.098 | +0.531 | 0.217 | 0.217 |
| backward_turn | -0.60 / -0.80 | +0.035 | -0.819 | 0.221 | 0.293 |
| forward_0.8 | +0.80 / 0.00 | +0.128 | -0.101 | 0.219 | 0.257 |
| turn_left_1.2 | 0.00 / +1.20 | -0.058 | +0.513 | 0.217 | 0.265 |

20 s 零指令站立阶段对比：

| 权重 | 平均 \|vx\| | 平均 \|vy\| | 平均 \|wz\| | XY 净漂移均值 | XY 净漂移最大 | 路径长度均值 | 物理摔倒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `model_6000` 基线 | 0.0317 | 0.0196 | 0.1094 | 0.484 | 0.540 | 0.826 | 0 |
| **`model_8000`** | **0.0093** | **0.0087** | **0.0671** | **0.122** | **0.138** | **0.230** | **0** |

站立阶段相对基线：平均 |vx| 降低 **70.7%**、平均 |wz| 降低 **38.7%**、XY
净漂移均值降低 **74.8%**、路径长度降低 **72.2%**；仍存在约 0.12 m/20 s
的慢漂移，不是严格零漂移。

移动指令阶段对比（8 场景平均绝对误差；同协议重跑）：

| 权重 | 平均 \|vx 误差\| | 平均 \|wz 误差\| | 站定/指令物理摔倒 |
| --- | ---: | ---: | ---: |
| `model_6000` 基线 | 0.369 | 0.359 | 0 / 0 |
| **`model_8000`** | **0.378** | **0.299** | **0 / 0** |

结论：细调后策略在零指令时明显更静（20 s 净漂移约 0.12 m），同时仍能
前进、后退和转向；转向误差下降约 16.5%，前进速度误差基本不变（略高
2.5%）。前进/后退速度仍只达到指令的约 16–20%（例如指令 0.6 m/s 时实测
约 0.10 m/s），**不是充分收敛的完美跟踪器**，但已同时具备“站立”和“移动”
两种行为。V1 的历史 150 步协议数据见验证报告 5.4；本次 `model_6000`/`model_8000`
对比均按上面的 1000+400 步协议重新评测。

## 回放与防错

回放（无窗口）：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
  "$HOME/桌面/leg/isaac51/venv/bin/python" -u scripts/rsl_rl/play_compat.py \
  --task Robotics-WheelLegged-V2-Flat-Play-v0 --num_envs 1 --headless \
  --max_steps 50 --checkpoint pretrained/wheel_legged_v2_flat/model_10000.pt
```

图形界面手动键盘控制（带窗口，关掉窗口后退出）：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
  "$HOME/桌面/leg/isaac51/venv/bin/python" -u scripts/rsl_rl/play_compat.py \
  --task Robotics-WheelLegged-V2-Flat-Play-v0 --num_envs 1 --real-time \
  --keyboard --keyboard_episode_length_s 600 \
  --checkpoint pretrained/wheel_legged_v2_flat/model_10000.pt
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
  --checkpoint pretrained/wheel_legged_v2_flat/model_10000.pt
```

启动后日志会打印形如 `http://127.0.0.1:8765/<token>/` 的页面地址。手机要
访问时，需要把这个端口暴露到手机能到达的网络（例如 localtunnel）；页面
地址里的随机 token 是控制凭据，不要公开分享。手机页面是**点按保持**式：
点「前进/后退/左转/右转」设置并保持命令，可同时前进和转向；点「停止」
让速度和转向归零；高度按钮每次改变 0.01 m；「复位」同时归零速度和高度。
手机页新增 **「重启回放（回到初始位姿）」** 按钮：点击后主循环会真正重置
环境 episode、把机器人放回初始位姿，命令归零、辅助重新建立，并清空服务端
与页面的 XY 轨迹；原来的「复位」仅清零速度和高度。
**零指令保持辅助**：当 vx/wz 命令都为 0 时，`RemoteControlState` 会用当前
yaw/XY 计算小幅 `vx/wz` 指令闭环，保持停下后的朝向和位置（约 0.6 s 后冻结
位置参考）；一旦再给前进/转向指令，辅助立即退出。它只作用于手机/遥控回放，
不是纯策略能力；纯权重仍有约 16° 偏航和 0.68 m/20 s 的残余漂移。
页面会同时显示命令值和实际 base 速度，便于判断跟踪效果。
页面中间还会用简单的 XY 曲线显示实际移动轨迹（绿色点为起点、红色点为
当前点），黄色箭头表示车头当前朝向（读取实时 `telemetry.yaw`，按与
XY 轨迹相同的坐标映射绘制），刷新页面后会从服务端重新获取本轮回放的轨迹。
页面右上角显示 **刷新率 FPS**（按最近约 2 秒内实际状态更新的次数计算；
SSE 正常时反映回放状态频率，连接失败回退轮询或断线为零时会明显下降）。
页面通过 SSE（`/api/stream`）实时推送命令、实际速度和增量轨迹，不再以
固定 0.5/1 秒轮询为主；连接失败或浏览器不支持 SSE 时自动回退到轮询。实际
更新频率受仿真步进和隧道延迟限制。

**电脑端交互（自由视角与外部扰动）**：手动回放默认不再锁定相机，右键拖动
旋转、滚轮缩放；手机遥控模式下 **W/S/A/D** 平移视角，按 **C** 把相机重新
同步到机器人（`--follow_camera` 可恢复自动跟随），按 **R** 重置当前回放
episode（回到初始位姿、清空轨迹和手机页面路径）。键盘模式下 W/S/A/D 仍
驱动机器人，不用作相机平移。Shift+左键**拖动**利用 Isaac Sim 原生交互模式
对点中的连杆施加持续拉力；Shift+左键**快速单击**会对 base 局部 Y 轴施加一次
1.2 N·m、6 个控制步的冲击力矩（`--impulse_torque` / `--impulse_steps` 可调），
按 **T** 也可触发同一冲击力矩。交互拖动需要 CPU PhysX：`--remote_control`
或 `--keyboard` 的手动回放启动时会自动切到 CPU，避免 GPU direct-API 下
`addForce` 的 PhysX 报错。

**固定轮子（仅回放，不重训）**：给 `play_compat.py` 加 `--lock_wheels`，会把
两个轮关节的播放目标固定在 0 rad，并写入零位置范围/零速度上限的 PhysX
硬限位，策略权重不变、不重新训练。轮速遥测会保持在 0 rad/s 左右；由于策略
原本按可滚动轮子训练，锁轮后机身仍可能由腿部动作产生原地晃动，这是预期
的分布外行为。

如果使用 localtunnel，首次用浏览器访问会看到 “Tunnel website ahead!”
提示，按页面要求输入上面显示的主机 IP 即可（每个客户端公网 IP 约 7 天
需要确认一次）。客户端处于同一 Wi-Fi 时，也可以直接用
`http://<电脑局域网IP>:8765/<token>/` 访问，不需要隧道。窗口关闭后该
临时链接即失效；手机远程模式同样会自动记录 CSV 并在视口画出实时轨迹。

请保持 `model_10000.pt`、`model_8000.pt`、`model_6000.pt` 与 `params/`
在同一目录下；
checkpoint guard 会读取
`params/env.yaml` 的 profile 与模型指纹。单独检查：

```bash
/home/user/桌面/leg/isaac51/venv/bin/python tools/modeling/check_checkpoint.py \
  --task Robotics-WheelLegged-V2-Flat-Play-v0 \
  --checkpoint pretrained/wheel_legged_v2_flat/model_10000.pt
```

## 已知限制

- 气弹簧按固件当前生效的 350 N/腿常力近似；线性曲线和实车标定仍是后续工作。
- 关节限位 ±3.2 rad、气弹簧行程 ±0.40 m 仍是交付占位值。
- `R_shank`/`R_short1` 的 CAD 惯量/质心异常警告仍在；本版训练沿用源数据。
- 速度跟踪只达到部分效果；前向速度尤其偏保守，实车部署前需要继续
  调奖励、课程和领域随机化。
- `model_10000` 纯策略零指令 20 s 仍有约 **16.6°** 偏航、**0.68 m** XY
  漂移；手机/遥控回放用零指令保持辅助闭环到近静止，纯策略若要自身
  严格静止，需要下一代观测加入 yaw/XY（会改变模型指纹）后重训。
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
