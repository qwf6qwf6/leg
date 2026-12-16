# wheel_legged v1/v2 接入与气弹簧训练验收记录

日期：2026-12-15（Asia/Shanghai）。本记录对应已合入 `main` 的自研轮腿 v1
接入代码（开发分支 `work/wheel-legged`），包括模型包、适配层、平地任务、
checkpoint guard 和权重。

## 1. 静态与资产

| 检查 | 命令/对象 | 结果 |
| --- | --- | --- |
| 几何帧修复幂等 | `fix_wheel_legged_frames.py --asset-dir .../v1` | 两个资产均 `[skip]`，前后 SHA256 相同 |
| 包静态校验 | `validate_bundle.py --bundle .../v1` | **PASS**，2 个警告：`R_short1` 质心距可见 AABB 0.103 m，`R_shank` 0.357 m |
| 拓扑 | URDF/清单 | 19 links；18 tree joints（16 可动 + 2 固定）+ 4 loops；总质量 10.0035 kg |
| 闭环零位残差 | 4 个 loop_joint | 最大 `0.000000 m` |
| 轮碰撞体 | L/R wheel | 中心偏移 `8.2e-8 / 1.4e-8 m`，半径 `0.068 m` |
| USD 加载 | 256 环境训练（`num_joints=16`, `num_bodies=19`） | 正常 |
| MuJoCo 加载 | scut_run 环境 MuJoCo 3.17.0，`wheel_legged_mujoco.xml` | 正常；23 qpos、22 nv、17 joints、574 geom、10.0035 kg、`nu=0` |

惯量警告保留了源 CAD 数据，未在本阶段自动改惯量。

## 2. Isaac 多环境

命令形式：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  tools/validation/isaac_env_smoke.py --profile wheel_legged_v1 \
  --num_envs 16 --steps 200 --action-mode zero --command-scale 0.0 --headless
```

- 16 环境、零动作、零指令：200 步，**0 次终止**，0 次 NaN；base 高度
  `0.145–0.217 m`，最大 roll/pitch 绝对值 `0.267 rad`。
- 256 环境、随机动作、默认指令课程：100 步，**1 次终止并自动重置于后续步**
  （100 步内），0 次 NaN；每步运行约 9.3k env-step/s。
- 256 环境、300 次迭代训练全程无运行错误；配置为 6 维动作/25 维观测，
  关节按显式名字解析为 `hip_ids=[1,0,3,2]`、`wheel_ids=[12,13]`。

## 3. 短训与回放

训练命令：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/rsl_rl/train_compat.py --task Robotics-WheelLegged-V1-Flat-v0 \
  --num_envs 256 --headless --max_iterations 300
```

- 300 次迭代、256 环境、`num_steps_per_env=24`；最终迭代 299/300 的
  **平均总奖励 3747.40**，**平均回合长度 999.00 / 999**；总 timesteps
  1,843,200。
- `pretrained/wheel_legged_v1_flat/model_299.pt` 来自该 run，旁边保存了
  `params/env.yaml`，guard 校验通过。
- 回放（`--max_steps 50`）日志确认 guard 通过，并打印
  `[INFO] Playback finished: steps=50`，rc=0。

续训链路用 8 环境验证：从 `model_299.pt` 加载，guard 校验通过，
`--resume_training --max_iterations 303` 实际继续到迭代 602 并保存新权重；
因此文档特别说明该参数在续训时是“额外迭代数”。该验证 run 只用于验证链路，
交付权重仍是 256 环境的 `model_299.pt`。

## 4. 切换与权重防错

- 正向：`check_checkpoint.py` 和实际 Play 对 `model_299.pt` 均通过；
  华南虎原任务直接运行 26k 权重，50 步回放 rc=0。
- 负向 1（缺元数据）：把华南虎 26k 权重传给 wheel_legged Play，guard 拒绝，
  退出码 **1**。
- 负向 2（profile 不一致）：伪造 `profile_id` / 指纹的临时 run，guard 拒绝。
- 负向 3（资产变更/指纹不一致）：guard 拒绝，错误中带当前/历史指纹。
- 单元测试 `tools/validation/test_checkpoint_guard.py` 覆盖正向、profile
  不一致、指纹不一致、缺 env.yaml、旧版任务自动跳过，结果 PASS。
- 华南虎 26k 权重 Play 与训练 smoke（1 次迭代，8 环境，rc=0）
  均通过，确认新增 import/guard 未破坏原任务。

旧版 SCUT 任务没有 profile，guard 校验故意跳过，不改变其权重格式和运行方式。

## 5. 2026-12-15 长训复测与气弹簧支撑修复

### 5.1 V1 续训结果

- 从 `pretrained/wheel_legged_v1_flat/model_299.pt` 加载，在 1024 环境、
  headless、`--resume_training` 下再训练 6000 轮；总迭代到 6299，
  最终平均总奖励 3121.33、平均回合长度 991.22/999，总 timesteps
  147,456,000，退出码 0。
- 新权重位于
  `logs/rsl_rl/wheel_legged_flat/2026-12-15_21-25-28/model_6299.pt`；
  该 run 的日志与权重未作为最终交付权重提交，避免把“站住但不动”的策略
  当作可跟踪策略。每 500 轮的 checkpoint 和 params 仍保留在本地 run 目录。

### 5.2 无头评测与根因

- 用 `tools/validation/eval_policy_metrics.py` 对 300 轮旧权重和 6299 轮新权重
  做固定指令评测：两者在 8 个前进/后退/转向/复合指令场景中均 0 摔倒，
  但实际速度几乎为 0。以前进 0.6 m/s 为例，`vx_mean≈0.002 m/s`；
  转向 1.0 rad/s 时 `wz_mean≈0.002~0.014 rad/s`；高度约 0.177 m。
- 开环轮速测试确认轮子会转：轮速动作 0.2/0.5 时轮子可达 ±8~21 rad/s、
  扭矩 ±3 N·m 饱和，但底盘 `vx≈0`、不产生位移；轮心高度约 0.08 m，
  只比轮半径 0.068 m 高约 1 cm，说明主轮没有承重，底盘由其他结构撑住，
  驱动力传不到地面。继续训练 V1 的迭代收益很低。
- 根因是 V1 环境没有建模气弹簧支撑。交付资产 README 已注明气弹簧没有
  力模型；新车下位机固件 `leg_ac6/My_Code/Chassis_Code/src/vmc.c` 当前
  生效的模型是 `gas_springs.F=350N`（每条腿），同文件注释里还有
  `0.23 m→0 N、0.15 m→350 N` 的线性曲线；华南虎开源环境同样有独立的
  spring actuator 和每步弹簧力施加流程。

### 5.3 V2 修复

- 新增 `wheel_legged_v2`（V1 目录、任务和指纹保持不变）。V2 的
  URDF/MJCF/USD 与 V1 完全相同，物理差异来自清单和训练环境：
  - `spring`：`L_spring_slide`、`R_spring_slide`，`mode: constant`，
    `force: 350.0 N`/腿；环境加独立 spring actuator 组并每步施加被动力，
    它不在 6 维策略动作中。
  - 观测：V2 在 V1 的 25 维后追加 base 机体线速度（3 维，×0.5）和
    base 相对场地实际高度（1 维），共 29 维；V1 保持 25 维和旧指纹
    `047fae60365f...`。
  - 训练高度：V2 初始 0.23 m、指令范围 [0.20, 0.24] m，对应气弹簧支撑
    后的平衡区间；V1 保持 0.21 m / [0.18, 0.21] m。
  - profile 指纹纳入 spring 和观测配置；V2 指纹为
    `e7145793d262...`，与 V1 不同，权重防错会互拒。
- 开环验证：两侧各 +350 N 时，base 从 V1 的约 0.145 m 抬到约 0.223 m，
  轮心落到 0.068 m 接地；施加力日志为 350 N/腿。负力或左右一正一负
  不能稳定支撑，因此采用两侧同向 +350 N。
- 静态校验 V2 PASS（仍保留 2 条 CAD 惯量/质心警告）；V2 smoke
  `obs_dim=29` 且 spring 关节和弹簧力缓冲已解析；V1 零动作 100 步仍 0
  摔倒；guard 单元测试覆盖 V1/V2 正向、互拒、缺元数据与旧版 SCUT 跳过。

### 5.4 V2 训练与最终无头评测

- V2 按 1024 环境、headless、seed=101、6000 轮从零训练；训练中途受到本机
  Harness 会话重启影响，分多次从最近 checkpoint 续跑：最终完整训练到
  iteration 6000，最终阶段从 `model_4000.pt` 续到 6000，并把保存间隔临时
  改为 100 轮，减少再次中断的损失。训练 run 为
  `logs/rsl_rl/wheel_legged_flat/2026-12-16_00-49-31/`，最终权重
  `model_6000.pt`；最后阶段末轮平均总奖励 **3578.50**、平均回合长度
  **999.00 / 999**，最后阶段总 timesteps 49,152,000。
- 续训时 `wheel_legged` 环境实现了 `set_training_progress` 钩子，
  `train_compat.py` 会把 runner 的当前迭代传给环境，指令课程从该迭代继续；
  避免从 `scale_init` 重置。`rsl_rl` 的 `init_at_random_ep_len=True` 会让
  续训最初约 42 轮的平均回合长度偏低，但每步奖励约为 3.5–4.2，属于统计
  假象而不是策略未加载；中途 `model_2500` 的无头评测确认 0 摔倒且已有部分
  跟踪。
- 最终无头评测（`eval_policy_metrics.py`，每场景 2 环境、共 16 环境、
  高度指令 0.22 m、先 150 步站定再 400 步固定指令）：站定与全部 8 个指令
  场景均 **0 摔倒**；结果如下（实测单位 m/s、rad/s）：

| 场景 | 指令 vx/wz | 实测 vx | 实测 wz | 高度均值 | 最大倾角 |
| --- | --- | ---: | ---: | ---: | ---: |
| forward_0.6 | +0.60 / 0.00 | 0.144 | -0.159 | 0.218 | 0.257 |
| backward_0.6 | -0.60 / 0.00 | -0.117 | 0.026 | 0.206 | 0.519 |
| turn_left_1.0 | 0.00 / +1.00 | 0.021 | 0.507 | 0.217 | 0.239 |
| turn_right_1.0 | 0.00 / -1.00 | 0.055 | -0.670 | 0.196 | 0.348 |
| forward_turn | +0.60 / +0.80 | 0.064 | 0.501 | 0.217 | 0.243 |
| backward_turn | -0.60 / -0.80 | 0.033 | -0.534 | 0.194 | 0.295 |
| forward_0.8 | +0.80 / 0.00 | 0.153 | -0.180 | 0.217 | 0.284 |
| turn_left_1.2 | 0.00 / +1.20 | 0.033 | 0.534 | 0.217 | 0.235 |

- 8 场景平均绝对误差：V2 最终 `|vx_err|=0.374`、`|wz_err|=0.359`；
  V1 300 轮为 0.401/0.603，V1 长训到 6299 为 0.403/0.594。V2 从“几乎不
  移动”变为所有指令下方向正确、能够前进/后退/转向，转向改善最明显；但
  前进/后退只达到指令的约 20–24%，转向约 50–67%，**仍不是充分收敛的
  完美速度跟踪器**，需要继续调奖励、课程和训练。

### 5.5 最终交付与验证

- 最终权重、配置、评测数据与说明放在 `pretrained/wheel_legged_v2_flat/`：
  `model_10000.pt`（当前最终，见 5.9）、`model_8000.pt`、`model_6000.pt`
  历史基线、`params/env.yaml`、`params/agent.yaml`、`eval_metrics.json`、
  `eval_metrics_model_9000_yaw_hold.json`、
  `eval_metrics_model_8000_yaw_baseline.json`、
  `eval_metrics_model_6000_baseline.json`、`README.md`。
- 评测后检查（5.4–5.8 阶段，model_6000/model_8000）：`check_checkpoint.py`
  对 V2 权重 PASS；headless `play_compat.py` 加载 V2 权重并打印
  `Playback finished: steps=50`；
  华南虎 26k 权重 headless Play 同样 rc=0；V1 `isaac_env_smoke`（8 环境、
  零动作）50 步 0 摔倒，观测仍为 25 维。V2 静态校验 PASS（保留 2 条惯量/
  质心警告），V1/V2 checkpoint guard 单元测试覆盖互拒。
- V2 的最终训练/评测保持了 V1 目录、V1 的 25 维接口和华南虎 V14 基线可
  切换；V1 的 300 轮权重仍在 `pretrained/wheel_legged_v1_flat/`，但只作为
  V1 链路验证和对照，不是速度跟踪控制器。

> 5.8 的站立/移动细调得到 `model_8000.pt`；5.9 的自转修复后，当前最终
> 权重为 `model_10000.pt`，`model_8000.pt`/`model_6000.pt` 保留为对照。

### 5.6 手动键盘回放

- `play_compat.py --keyboard` 已适配 wheel_legged profile：环境暴露
  `command`/`height_cmd`，手动模式在 reset 时保留操作员指令，并把
  `vx`、`wz`、高度限幅到清单训练范围；W/S 为前进/后退、A/D 为左/右转、
  Z/X 为升/降高度、L 复位。V2 实测初始高度 0.230 m，键盘速度灵敏度
  0.800/1.200（对应 `vx=±0.8 m/s`、`wz=±1.2 rad/s`），高度限制
  0.20–0.24 m；Q 跳跃不属于本模型。
- 无头接口测试验证了：手动指令从 `command` 视图同步到观测、越界值被
  限幅到范围、手动指令在 reset 后保留；正常无头回放和 checkpoint guard
  仍通过。GUI 手动模式启动日志显示“键盘控制模式已启用”“初始高度命令:
  0.230”和最终权重校验通过，实际按键需在 Isaac Sim 窗口有焦点时使用。
- 手动模式默认记录机器人实际 base 轨迹（不是指令轨迹），写入
  `logs/play_trajectories/wheel_legged_v2_<时间戳>.csv`，关窗时生成同名
  XY/高度 PNG。无头 50 步回放实测生成 51 个采样（含初始姿态）及图像，
  列包含世界坐标、yaw、命令和实际速度；手动 GUI 启动日志确认自动记录
  已启用。当前机器实际运动为部分跟踪，轨迹以实际 base 位移为准。
- 手动 GUI 另在视口地面用 `VisualizationMarkers` 实时显示实际轨迹：青色
  球点表示路径、橙色球表示起点；重启后的窗口截图中已确认橙色起点和青色
  轨迹点可见，轨迹随 base 位移增长；无头模式不创建该可视化。

### 5.7 手机网页遥控

- `play_compat.py --remote_control` 会启动 token 保护的 HTTP 页面；手机端
  采用点按保持命令（前进/后退/左/右可组合，停止归零，高度步进 0.01 m），
  页面同时显示命令和实际 base 速度。远程命令经过与键盘相同的训练范围
  限幅，并接入相机跟随、CSV 记录和视口实时轨迹；页面还用 canvas 显示
  实际 base 的简单 XY 轨迹（起点、当前点），服务端提供 `/api/trajectory`。
- 手机页面原先每 0.5 秒取状态、每 1 秒取轨迹，而 localtunnel 单次请求往返
  约 0.5 秒，视觉刷新明显偏低。现改为 `/api/stream` 的 SSE 推送，状态变化
  时下发命令/实际值和增量轨迹；实测公网 SSE 连接后版本从 460 连续推进到
  496，事件连续到达；仅在 SSE 不可用/出错时回退轮询。
- 通过 localtunnel 暴露端口后，带 `bypass-tunnel-reminder` 请求头的公网
  测试通过：页面可读、`forward` 把命令置为 `vx=0.8`，2.5 秒后 base 位置
  和实际速度发生变化；再发 `left` 后指令为 `vx=0.8, wz=1.2`，实际
  `wz≈0.40 rad/s`；随后 `stop`/`reset` 把命令清零。同一 Wi-Fi 下
  `http://<局域网IP>:8765/<token>/` 也可直接打开。
- 浏览器访问 localtunnel 公网链接时会出现 “Tunnel website ahead!” 提示，
  按页面提示输入隧道主机 IP 即可（本机可用 `https://loca.lt/mytunnelpassword`
  查询）；该提示每个客户端公网 IP 约 7 天出现一次。链接和 token 是临时的，
  关闭回放后失效。

### 5.8 站立/移动细调（model_8000）

- 现象：`model_6000` 已能响应前进/后退/转向，但零指令仍持续漂移。2026-12-16
  用参考华南虎 V14 flat 的策略从 `model_6000.pt` 续训 2000 轮（最终
  iteration 8000），目标是在保持移动响应的同时显著改善零指令原地站立。
- 训练策略（仅 V2 训练任务，Play 与 V1 不变）：
  - 华南虎参考：`rel_standing_envs≈0.1`、指令 5–15 s 重采样、零指令附近
    `stand_still_lin_vel` 惩罚，以及 exp + 平方速度跟踪惩罚。
  - 本次 `WheelLeggedFlatFineTuneEnvCfg`：站立指令比例 **0.2**（每次把
    `vx`、`wz` 同置零，高度仍随机）、训练期 **5–15 s** 随机重采样、站立
    线性惩罚 `-1.0*(|vx|+|vy|)`（`|cmd_vx|<0.1`）、站立偏航惩罚
    `-0.5*|wz|`（`|cmd_wz|<0.1`）、平方跟踪惩罚
    `-1.0*(vx-cmd_vx)^2` / `-1.0*(wz-cmd_wz)^2`，叠加原有 exp 跟踪。
  - 训练任务 `Robotics-WheelLegged-V2-Flat-v0` 现在使用该配置；
    `-Flat-Play-v0` 仍用全幅固定命令配置。改动只在奖励和指令采样，
    观测、动作、网络和模型指纹不变；PPO 继续使用 `--resume_training` 的
    优化器/迭代计数。
- 训练运行：1024 环境、headless、seed 101，从 `model_6000.pt` 用
  `--resume_training --max_iterations 2000 --save_interval 100` 续训；
  run `logs/rsl_rl/wheel_legged_flat/2026-12-16_02-46-15_v2_stand_move_ft/`，
  最终 `model_8000.pt`。末轮平均总奖励 **3514.15**、平均回合长度
  **989.88 / 999**，训练耗时约 2090 s，总 timesteps 49,152,000；日志：
  `isaac51/train_wheel_legged_v2_stand_ft.log`。新奖励项使该奖励数值不能与
  细调前的 3578.50 直接横比。
- 评测方法修正与结果：`eval_policy_metrics.py` 现在把零指令阶段的 1000 步
  （20 s）XY 净漂移、最大位移、路径长度和平均 |vx|/|vy|/|wz| 单独输出，
  并在评测期间临时延长 episode 长度，避免 20 s 超时重置干扰“静止”数据；
  物理摔倒与超时分别计数。16 环境、高度指令 0.22 m、1000 步零指令 +
  400 步固定指令，两个权重均为 0 物理摔倒、0 超时。

| 指标（1000 步/20 s 零指令） | model_6000 基线 | model_8000 | 变化 |
| --- | ---: | ---: | ---: |
| 平均 \|vx\| | 0.0317 | 0.0093 | -70.7% |
| 平均 \|vy\| | 0.0196 | 0.0087 | -55.8% |
| 平均 \|wz\| | 0.1094 | 0.0671 | -38.7% |
| XY 净漂移均值 (m) | 0.484 | 0.122 | -74.8% |
| XY 净漂移最大 (m) | 0.540 | 0.138 | -74.4% |
| 路径长度均值 (m) | 0.826 | 0.230 | -72.2% |
| 物理摔倒 | 0 | 0 | — |

- 移动阶段（8 场景平均绝对误差，使用同一 1000+400 步协议重跑）：
  `model_6000` 为 `|vx_err|=0.369`、`|wz_err|=0.359`；`model_8000` 为
  `|vx_err|=0.378`、`|wz_err|=0.299`（`|wz|` 下降 16.5%，`|vx|` 略高
  2.5%）。前进/后退实测仍偏保守（指令 0.6–0.8 m/s 时约 0.09–0.14 m/s），
  但方向仍正确且 8 个场景全部 0 摔倒。
- 结论：`model_8000` 已同时具备原地站立和移动响应：20 s 零指令净漂移
  从 0.48 m 降到 0.12 m，移动时的转向跟踪改善、前进能力基本保持；但
  0.12 m/20 s 的残余慢漂移和偏保守的前进速度仍未完全收敛，后续可继续
  增加站立训练/调整奖励。最终归档在同一模型的 `model_8000.pt` 与
  `eval_metrics.json`；基线为 `model_6000.pt` 与
  `eval_metrics_model_6000_baseline.json`。
- 归档验证：`check_checkpoint.py` 对 `model_8000.pt` 与 `model_6000.pt`
  均 PASS；checkpoint guard 正/反/缺元数据/旧版 SCUT 单元测试 PASS；
  headless `play_compat.py --max_steps 50` 加载 `model_8000.pt` 返回 rc=0
  并打印 `Playback finished: steps=50`。

### 5.9 零指令自转修复（model_10000）

- 2026-12-16 在线测试发现 `model_8000` 在零指令时持续自转：实时采样约
  **1.2°/s**，20 s 无头评测净偏航均值 **51.54°**；5.8 只统计了瞬时
  `|wz|` 和 XY 漂移，漏掉了累计偏航，因此没有暴露这个问题。
- 根因：V2 的 29 维 policy 观测包含 base 线速度/角速度、关节和命令，
  但不含绝对 yaw/XY。仅靠“零指令静止”的历史参考奖励无法被策略观测，
  策略只能在统计上压低平均角速度，无法真正闭环到参考朝向/位置。
- 代码与训练：
  - `env_cfg.py/env.py` 增加 `rew_yaw_hold`（`|cmd_wz|<0.1` 时对进入
    零偏航段时的 yaw 误差平方惩罚）并把 `rew_stand_wz` 加强为 -1.0；
    `reward` 在 episode reset 和指令重采样时正确建立/清除参考。
  - 从 `model_8000` 续训 1000 轮（`2026-12-16_08-28-45_v2_yaw_hold_ft`，
    末轮奖励 3574.17，总 timesteps 24,576,000，耗时约 1136 s），得到
    `model_9000`。纯策略 20 s 零指令净偏航降到 **15.97°**，但 XY 净漂移
    因“靠前进修正偏航”恶化到 **0.730 m**，不验收。
  - 再增加 `rew_stand_xy_pose`（`|cmd_vx|<0.1` 时惩罚相对进入该状态时
    的 XY 位置误差），从 `model_9000` 续训 1000 轮
    （`2026-12-16_08-49-49_v2_xy_hold_ft`，末轮奖励 3669.46，总
    timesteps 24,576,000，耗时约 1057 s），得到 `model_10000`。纯策略
    20 s 零指令：净偏航 **16.57°**、XY 净漂移 **0.681 m**、平均
    `|vx|=0.0329`、`|wz|=0.0348`；8 个移动场景平均 `|vx_err|=0.319`、
    `|wz_err|=0.210`（`model_8000` 为 0.378/0.299），0 物理摔倒、0 超时。
    两个保持奖励的参考量不可观测，因此仍未让纯策略绝对静止。
- 手机/遥控回放控制层修复（`scripts/rsl_rl/play_remote.py`）：
  `RemoteControlState.apply_to_env` 在 vx/wz 命令均为 0 时进入保持辅助，
  立即用 `wz` 修正 yaw，约 0.6 s 停稳后再用 `vx` 修正 XY；一旦用户给
  前进/转向指令，辅助立即退出。它利用已有 vx/wz 指令输入，不改模型、
  观测或动作维度。`eval_policy_metrics.py` 也新增净偏航指标。
  - 实时验证（model_10000 + 辅助）：启动后 14 s 零指令净偏航 **0.03°**、
    XY 净漂移 **0.0015 m**；`forward` 4 s 后实际 `vx≈+0.125 m/s`、位移
    约 0.27 m，`left` 2 s 后实际 `wz≈+1.56 rad/s`，命令均能正常生效；
    停止后再零指令 10 s 净偏航约 -0.4°，但 XY 仍有约 0.13 m 的残余
    滑动（位置辅助对速度响应偏慢）。
- 当前最终归档：`model_10000.pt`、`eval_metrics.json`、
  `eval_metrics_model_9000_yaw_hold.json`、
  `eval_metrics_model_8000_yaw_baseline.json`；基线 `model_8000` 的净
  偏航为 51.54°、XY 净漂移 0.122 m，纯策略下偏航明显降低、XY 变差。
  若需要模型本身绝对原地静止，下一代模型应把 yaw/XY 参考并入观测并
  改变指纹后重训。
- 归档验证：`check_checkpoint.py` 对 `model_10000.pt`、`model_8000.pt`
  均 PASS；checkpoint guard 正/反/缺元数据/旧版 SCUT 单元测试 PASS；
  手机回放已实际加载 `model_10000.pt` 并完成上面两次在线零指令/移动/
  保持测试。

### 5.10 手机页重启回放按钮

- 手机页新增「重启回放（回到初始位姿）」按钮，POST `/api/action` 的
  `restart`。主循环消费该请求后调用 wrapped `env.reset()`（必须在
  `torch.inference_mode()` 内，否则会触发 inference tensor 的 in-place
  写入异常），同时清零命令、复位到默认高度、重建零指令保持辅助，并清空
  服务端和页面的 XY 轨迹；原有「复位」仍只清零速度/高度。
- 实测：前进 3 s 后 x≈0.076、y≈0.016、yaw≈-0.074；点击重启后 1.5 s
  x≈0.017、y≈0.017、yaw≈0.006，命令为 0，`/api/trajectory` 的 generation
  递增且点数重新从 1 开始；回放进程未崩溃，日志打印
  `手机端请求重启回放：环境已重置到初始位姿`。

### 5.11 手机页车头方向箭头

- XY 轨迹画布在当前机器人实时位置（`telemetry.x/y`）绘制红点，并用黄色
  箭头按 `telemetry.yaw` 旋转到世界朝向；箭头的长度在画布像素上固定，
  不是速度矢量。当前位姿不可用时退回最后轨迹点，仅显示红点。
- 用 `PAGE_HTML` 离线 mock 数据（yaw=0.9 rad、沿弧线路径）做无头 Chrome
  预览确认箭头与轨迹方向一致；JS 通过 `node --check`。实际手机回放已
  重启加载新页面。

### 5.12 手机页刷新率 FPS

- 页面右上角新增刷新率徽标，按最近 2 s 滑窗内实际收到的状态更新次数计算
  FPS；断线/无更新时归零。它统计的是页面状态更新频率，不是浏览器合成的
  60 Hz 显示帧率。
- 离线 mock 页面（无 SSE、回退 500 ms 轮询）预览显示 `刷新率 2.0 FPS`，
  与轮询频率一致；实际手机回放由 SSE 推动，刷新率随回放状态频率变化。

### 5.13 手动回放自由视角与外部扰动

- 手动 GUI 回放默认解除相机跟随（`--follow_camera` 才恢复锁定）；按 **C**
  重新把视角同步到机器人，实际测试日志打印
  `[INFO] 视角已同步到机器人（C）`。
- 手机遥控模式下 **W/S/A/D** 平移自由视角（keyboard 模式的 W/S/A/D 仍属于
  机器人控制，不启用车移动）；按 **R** 发送一次完整回放重启请求，重置
  episode、清空页面/视口轨迹并同步视角。WASD 已实测：W 按住时相机
  eye/target 同步向当前朝向平移（例如 eye x -2.28→-2.02 m、target x
  0.72→0.98 m），A/S/D 共用同一水平相机平移逻辑；R 已实测日志与重置行为。
- Shift+左键拖动使用 Isaac Sim 原生 interactive force，对点中的连杆施加
  持续拉力；CPU PhysX 下实测可移动/扰动 model_11200 且无
  `addForce` PhysX 报错。GPU direct API 会拒绝 articulation link 的
  `addForce`，因此 `--remote_control`/`--keyboard` 手动回放会自动切到 CPU。
- Shift+左键快速单击通过鼠标状态轮询/事件识别，对 base 局部 Y 轴施加
  `--impulse_torque`（默认 1.2 N·m）× `--impulse_steps`（默认 6 个控制步）
  的外部冲击力矩；按 **T** 也可触发。已实测日志打印
  `[INFO] 施加外部冲击力矩（局部 Y 轴 1.20 N·m，6 个控制步）`。
  Shift+拖动时点击判定会因位移超过阈值而取消，只保留持续拉力。
- CPU 手动回放实测模型可正常推理、手机页正常，状态更新约 **18.5 FPS**；
  相机与扰动输入不改变模型或训练代码。

### 5.14 回放时固定轮子（不重训）

- `play_compat.py --lock_wheels` 是纯回放开关，不修改策略权重、不重新训练：
  轮关节位置目标固定为 0 rad，并把轮子的位置范围设为 `[0, 0]`、最大关节
  速度设为 0 写入 PhysX；同时将轮执行器刚度/阻尼/effort limit 提高到
  80/8/15，作为硬限位的安全兜底。
- 实测 model_11200 加 `--lock_wheels` 后，手机遥测 `wheel_left/wheel_right`
  连续为 `0.0 rad/s`，轮关节位置保持在 0；CPU 回放无 PhysX 报错。由于权重
  没有在锁轮条件下重训，腿部策略会让机身出现原地晃动/跳动，属预期的分布外
  现象。

## 6. 未完成/明确限制

- V1 300 次是链路验证短训；V1 继续训练到 6299 仍无法跟踪，根因是气弹簧
  未建模。V2 训练到 6000 后能响应指令，但只达到部分速度跟踪；细调
  `model_8000` 时零指令 XY 净漂移 0.122 m；`model_10000` 纯策略下净偏航
  16.57°、XY 0.681 m，手机/遥控回放靠零指令保持辅助才接近静止；纯模型
  仍缺绝对 yaw/XY 观测，不能自身严格原地静止；
- V2 目前使用固件中的 350 N/腿常力近似，尚未按线性曲线/实车标定；关节
  限位和弹簧行程仍是交付占位值；
- `R_shank`/`R_short1` 等 CAD 惯量/质心异常仍是已知警告；
- 新模型没有 ONNX 导出、没有 MuJoCo 主动驱动/策略 sim2sim；
- V2 训练经历 Harness 会话重启，最终结果是从 2500/3000/4000 等最近
  checkpoint 续跑得到的；细调阶段从 `model_6000` 续训 2000 轮，保存间隔
  为 100 轮，之后从 `model_8000` 再续训两段各 1000 轮到 `model_10000`，
  不是一次无中断的长训；
- v1 在验证后不应原地修改；改版请用 `new_model_version.py` 新建版本。
