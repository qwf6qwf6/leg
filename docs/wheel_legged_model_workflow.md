# 自研轮腿模型接入、改版与切换流程

本说明对应 `wheel_legged` 版本化模型包和 `Robotics-WheelLegged-V*` 平地任务。
目标：改模型时不破坏华南虎 V14 原任务；新模型和旧版本都能通过任务名切换，
并且错误权重不会被加载。

以下命令假设（本机路径，可按实际机器修改）：

```bash
export REPO="$HOME/桌面/leg/isaac/wheeled-legged_RL-main"
export ISAACLAB="$HOME/桌面/leg/isaac51/IsaacLab-2.3.2"
export PY="$HOME/桌面/leg/isaac51/venv/bin/python"
```

## 1. 模型包与自动注册

模型包放在：

```text
source/agent_world/agent_world/assets/robots/wheel_legged/<version>/
  manifest.yaml
  wheel_legged.urdf
  meshes/
  usd/wheel_legged.usd
  wheel_legged_mujoco.xml
```

`agent_world.robots` 启动时扫描 `robots/*/*/manifest.yaml`。清单有效时自动
注册两个 gym 任务：

```text
<task_prefix>-Flat-v0        训练
<task_prefix>-Flat-Play-v0   回放
```

所以**新增版本不需要修改 `agent_tasks` 代码**。当前版本：

| 版本 | profile | 训练任务 | 回放任务 |
| --- | --- | --- | --- |
| v1 | `wheel_legged_v1` | `Robotics-WheelLegged-V1-Flat-v0` | `Robotics-WheelLegged-V1-Flat-Play-v0` |
| 华南虎 V14 | SCUT 原实现 | `Robotics-Wheelbipe-V14-Flat-v0` | `Robotics-Wheelbipe-V14-Flat-Play-v0` |

重复的 `profile_id` 或 `task_prefix` 会被 registry 跳过（默认只警告）；坏包
也会被隔离，不会阻止华南虎任务注册。`manifest.yaml` 是唯一数据入口：
动作顺序/符号/默认位、执行器参数、指令范围和几何修复记录都在里面。
适配层按显式关节名查找 4 个髋和 2 个轮，因此不依赖 USD 的遍历顺序。

环境/适配层位于：

```text
source/agent_world/agent_world/robots/profile.py
source/agent_world/agent_world/robots/registry.py
source/agent_world/agent_world/robots/checkpoint.py
source/agent_tasks/agent_tasks/direct/wheel_legged/
```

新环境是独立的 `DirectRLEnv`：6 维动作（4 髋位置 + 2 轮速度）、25 维观测；
不再包含华南虎的云台/多关节动作或弹簧力模型。华南虎原环境没有改动。

## 2. 修改模型并新增版本

### 2.1 复制一个新版本

推荐先复制当前最新版本（当前为 V2），再在新目录中改；不要原地覆盖已有版本。

```bash
cd "$REPO"
/home/user/桌面/leg/isaac51/venv/bin/python tools/modeling/new_model_version.py \
  --source source/agent_world/agent_world/assets/robots/wheel_legged/v2 \
  --name v3
```

脚本会复制目录，并把 `profile_id`、`task_prefix`、`version` 改成唯一值：

```text
wheel_legged_v3
Robotics-WheelLegged-V3
```

复制的资产哈希仍与旧资产相同，所以先不改模型时包是有效的；替换资产后再
执行下面的步骤。

### 2.2 替换 CAD 导出

用新 URDF、`meshes/`、MJCF 替换 v3 中同名文件。如果新旧 URDF 的文件名不同，
同时更新 `manifest.yaml` 的 `asset.urdf` / `asset.usd` / `asset.mjcf`。

### 2.3 修复几何帧（仅当交付导出仍带有该固定偏移时）

```bash
"$PY" tools/modeling/fix_wheel_legged_frames.py --asset-dir \
  source/agent_world/agent_world/assets/robots/wheel_legged/v3
```

脚本会检测轮碰撞体是否已经在轮心；已修复则跳过。它只为这个已知的
`[0.371560195, 0.0, -0.171893123] m` 平移而写，**不会修惯量/质心**。
如果新导出有不同的几何偏移，`validate_bundle.py` 的轮心距离检查会失败，
请先修原始导出，不要盲目平移。

### 2.4 重新转换训练 USD

```bash
cd "$ISAACLAB"
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/tools/convert_urdf.py \
  "$REPO/source/agent_world/agent_world/assets/robots/wheel_legged/v3/wheel_legged.urdf" \
  "$REPO/source/agent_world/agent_world/assets/robots/wheel_legged/v3/usd/wheel_legged.usd" \
  --headless --joint-stiffness 0.0 --joint-damping 0.05 --joint-target-type none
```

不要加 `--merge-joints`，不要把 base 固定；执行器由环境配置施加。转换输出
应包含 `usd/wheel_legged.usd` 和 `usd/configuration/` 分层文件。

### 2.5 更新清单哈希并校验

```bash
cd "$REPO"
"$PY" tools/modeling/update_manifest_hashes.py --bundle \
  source/agent_world/agent_world/assets/robots/wheel_legged/v3
"$PY" tools/modeling/validate_bundle.py --bundle \
  source/agent_world/agent_world/assets/robots/wheel_legged/v3
```

静态校验检查哈希、拓扑、关节名、总质量、闭环残差、轮碰撞体对齐和明显
惯量/质心异常。惯量/质心异常当前是警告，不是自动修复；接入新模型时需要
人工检查警告，尤其是子装配体帧。

### 2.6 运行环境 smoke 测试

```bash
cd "$REPO"
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  tools/validation/isaac_env_smoke.py --profile wheel_legged_v3 \
  --num_envs 16 --steps 200 --action-mode zero --command-scale 0.0 --headless
```

再用随机动作和更多环境数检查一次：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  tools/validation/isaac_env_smoke.py --profile wheel_legged_v3 \
  --num_envs 256 --steps 100 --action-mode random --headless
```

对无气弹簧的版本（如 V1），零动作、零指令下若出现终止，先查初始姿态、
碰撞和惯量，不要直接开始训练。对带气弹簧的版本（当前 V2，以及从 V2 复制
的 V3 示例），零动作没有主动平衡时会摔倒，`isaac_env_smoke.py` 会自动跳过
这个终止断言；这不能作为“模型坏了”的判据，需要先训练出平衡策略。随机动作
下出现少量终止并自动重置是正常的。

### 2.7 短训/回放，然后提交

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/rsl_rl/train_compat.py \
  --task Robotics-WheelLegged-V3-Flat-v0 --num_envs 256 --headless --max_iterations 300
```

用新任务名做一次短训，确认回合长度和奖励有变化后，再把改版资产、清单和
验证结果 commit/push。需要保留旧权重时，让旧版本留在旧目录；checkpoint
guard 会根据指纹拒绝跨版本加载。

### 2.8 气弹簧与观测扩展（当前 V2）

- 可选的 `spring` 段把气弹簧关节从“纯被动滑动副”变为受力滑动副：
  `joints` 列出 prismatic 关节，`mode: constant`、`force` 为每条腿的恒力，
  `actuator` 给出 spring 执行器参数。环境会创建独立的 spring actuator 组，
  每步对该组写入 effort target；它不是 6 维策略动作，不会被动作向量控制。
  若固件启用了按行程变化的力曲线，应先把 `SpringSpec`/环境施力从 constant
  扩展为对应模式，并同步更新清单与指纹。
- 可选的 `observation` 段决定策略输入是否追加 base 线速度和 base 实际高度。
  V1 不含该段，保持 25 维和旧指纹；V2 打开两项，追加 3 维线速度（×0.5）
  与 1 维高度，共 29 维。改动观测布局会改变指纹，不能跨版本加载权重。
- 当前 V2 的 spring 值为新车固件 `leg_ac6/My_Code/Chassis_Code/src/vmc.c`
  中生效的 `F=350N`/腿；其线性曲线注释（0.23 m→0 N、0.15 m→350 N）和
  实车标定仍是后续升级项。V2 训练高度区间为 [0.20, 0.24] m；这是按
  350 N 常力支撑后的平衡高度定的，不是 CAD 零位高度。
- 从 V2 复制出的 V3 会继承 spring 和 29 维观测；如果新机器人/新训练任务
  不需要它们，应在 V3 清单中显式删除或关闭，避免继承错误的物理假设。

## 3. 切换模型与回放

切换就是选择对应的任务名，不需要改代码：

```bash
# 自研轮腿 V2（气弹簧版，当前交付权重）
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/rsl_rl/play_compat.py \
  --task Robotics-WheelLegged-V2-Flat-Play-v0 --num_envs 1 --headless \
  --max_steps 100 --checkpoint pretrained/wheel_legged_v2_flat/model_10000.pt

# 自研轮腿 V1（无气弹簧旧版权重，只作对照）
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/rsl_rl/play_compat.py \
  --task Robotics-WheelLegged-V1-Flat-Play-v0 --num_envs 1 --headless \
  --max_steps 100 --checkpoint pretrained/wheel_legged_v1_flat/model_299.pt

# 华南虎原版 26k（同一份代码、同一套脚本）
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/rsl_rl/play_compat.py \
  --task Robotics-Wheelbipe-V14-Flat-Play-v0 --num_envs 1 --headless \
  --max_steps 100 --checkpoint pretrained/wheelbipe_v14_flat_26k/model_26000.pt
```

切换版本时选旧 profile 的任务和旧权重即可。`main` 同时包含华南虎 V14 任务
和自研轮腿 v1/v2 任务；纯华南虎 V14 基线保存在 `scut-v14-baseline` 分支和
`baseline-scut-v14-runnable` 标签中，可随时对照。

无窗口回放用 `--headless`；要看画面或手动控制时改成带窗口运行，并给
`play_compat.py` 加 `--real-time`。wheel_legged profile 支持 `--keyboard`
手动键盘输入：`W/S` 前进/后退、`A/D` 左/右转、`Z/X` 升/降高度、`L` 复位；
命令会按清单的训练范围限幅，并在 reset 时保留手动指令。完整按键说明和
启动命令见 `pretrained/wheel_legged_v2_flat/README.md`。手动回放还会自动
记录实际 base 轨迹（`logs/play_trajectories/wheel_legged_v2_<时间戳>.csv`，
关窗时生成同名 XY/高度图）；带窗口时视口地面实时显示青色轨迹球点与橙色
起点。其他回放可用 `--record_trajectory` 显式开启。

手机控制：`play_compat.py` 加 `--remote_control --remote_port 8765` 会启动
带随机 token 的 HTTP 服务，日志会打印本地控制页地址；再通过 localtunnel
等隧道暴露该端口，即可在手机浏览器点按 W/S/A/D 式按钮移动。该模式自动
启用手动指令、实际轨迹记录和视口轨迹显示；启动命令与手机端
的注意事项见 `pretrained/wheel_legged_v2_flat/README.md`。手机页面也会显示
一条简单的实际 XY 轨迹（起点、当前点），并通过 SSE 实时推送状态和增量
轨迹（当前点的黄色箭头表示车头朝向；右上角显示状态更新刷新率 FPS），
断线时回退轮询。
手机页的“重启回放”按钮会通过 `/api/action` 的 `restart` 请求重置环境
episode（初始位姿、命令归零、清空页面轨迹），不同于只清零速度和默认高度
的旧“复位”按钮。
手动回放默认不锁视角：右键/滚轮自由观察，手机遥控模式下 W/S/A/D 平移
视角，按 C 同步视角，按 R 重置当前回放 episode；需要自动跟随时加
`--follow_camera`。外部扰动：Shift+左键拖动持续施力，Shift+左键快速单击
施加冲击力矩，T 也触发同一冲击力矩。鼠标拖动必须使用 CPU PhysX，手动回放
启动时会自动切到 CPU。
`--lock_wheels` 只影响回放：不重训模型，把轮关节目标固定到 0 rad 并写入零
位置范围/零速度上限的物理硬限位；手机遥测轮速应接近 0，机器人机身由腿部
策略维持。
由于 V2 的 29 维观测不含绝对 yaw/XY，当前手机/遥控回放在 vx/wz 命令都
为 0 时会启用零指令保持辅助（`play_remote.RemoteControlState`）闭环修正
yaw 和停稳后的 XY；用户再给移动指令时辅助退出。纯策略本身仍有残余漂移，
见验证报告 5.9。

## 4. 训练、续训与回放

训练命令里任务名选 profile，其余参数沿用原训练脚本：

```bash
cd "$REPO"
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/rsl_rl/train_compat.py \
  --task Robotics-WheelLegged-V1-Flat-v0 --num_envs 256 --headless \
  --max_iterations 20000
```

当前带气弹簧的 V2 由于动力学和 29 维观测都与 V1 不同，需要从新动力学
重新训练，不能直接把 V1 的 25 维权重当 checkpint 加载；本次交付使用
1024 环境、无窗口、每 500 轮保存：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/rsl_rl/train_compat.py \
  --task Robotics-WheelLegged-V2-Flat-v0 --num_envs 1024 --headless \
  --seed 101 --max_iterations 6000
```

V2 的训练任务当前使用 `WheelLeggedFlatFineTuneEnvCfg`（参考华南虎的站立
指令采样、5–15 s 重采样、零指令静止惩罚、平方速度跟踪奖励，以及
`rew_yaw_hold`/`rew_stand_xy_pose` 航向与位置保持项），而
`Robotics-WheelLegged-V2-Flat-Play-v0` 仍使用 `WheelLeggedFlatPlayEnvCfg`；
V1 的训练任务保持原 `WheelLeggedFlatEnvCfg`。这只影响训练时的指令与奖励，
不改变观测、动作或模型指纹。注意保持项的参考 yaw/XY 不在观测中，只能作
训练正则；当前最终模型为 `model_10000.pt`（零指令自转修复后）。站立/移动细调用例：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/rsl_rl/train_compat.py \
  --task Robotics-WheelLegged-V2-Flat-v0 --num_envs 1024 --headless \
  --seed 101 --checkpoint pretrained/wheel_legged_v2_flat/model_6000.pt \
  --resume_training --max_iterations 2000 --save_interval 100
```

默认每 500 轮保存一次；如果会话/机器不稳定，可加
`--save_interval 100` 临时提高保存频率。它只改变 checkpoint 保存频率，
不改变模型指纹或策略。续训时也可用它避免一次中断损失过多迭代。

续训：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/rsl_rl/train_compat.py \
  --task Robotics-WheelLegged-V1-Flat-v0 --num_envs 256 --headless \
  --checkpoint pretrained/wheel_legged_v1_flat/model_299.pt --resume_training \
  --max_iterations 3000
```

**重要**：在 `--resume_training` 路径下，`--max_iterations` 是“额外再训练
多少次”，不是目标总迭代数。验证时从 299 续训、`--max_iterations 303`
实际跑了迭代 300–602。日志会新建一个带配置的目录。

自研轮腿环境实现了 SCUT V14 同款的 `set_training_progress` 续训钩子：
`train_compat.py` 会把 runner 当前迭代传给环境，指令课程从该迭代对应的
env-step 位置继续，不会在续训时从 `scale_init` 重新爬升。若训练被中断，
从最近的 500 轮 checkpoint 用 `--resume_training` 继续，并在日志里确认
`Learning iteration` 从该轮之后开始。注意 `rsl_rl` 的
`init_at_random_ep_len=True` 会让续训最初约 42 轮的平均回合长度偏低，
判断策略是否加载成功应看每步奖励（正常约 3.5–4）而不是首轮回合长度；
V2 的中途 checkpoint 无头评测可进一步验证权重。

回放时 `play_compat.py` 会在 `env.reset()` 后进入实际循环，结束时打印
`[INFO] Playback finished: steps=N`。`--max_steps` 用于无人值守验证。
ONNX/JIT 自动导出在这个 2.x 兼容层中被故意关闭；需要部署格式时要单独做
导出适配，不要假设 Play 会生成 `exported/policy.onnx`。

## 5. 权重防错（profile checkpoint guard）

训练和回放入口现在都会调用：

```text
agent_world.robots.checkpoint.validate_checkpoint_for_task
```

它只对带 profile 的新任务生效：

1. 从 checkpoint 所在目录及上一级目录寻找 `params/env.yaml`；
2. 读取训练时的 `profile_id`、`model_fingerprint`；
3. 与当前任务的 profile/fingerprint 比较；不一致或缺少元数据时拒绝加载。

`model_fingerprint` 包含 profile id/version、URDF/USD 哈希以及动作关节/
分组/符号/默认位。从 V2 起，气弹簧参数（关节、模式、力、执行器参数）和
观测扩展标志（base 线速度、base 高度）也进入指纹。**修改模型资产、动作
映射或这些输入会改变指纹**；只调奖励、指令范围、髋/轮 PD 增益等训练配置
不会改变指纹，但这类改动应按项目版本管理习惯记录，必要时也要开新 profile
版本。V1 不含 spring/observation 段，原指纹保持不变；V2 与 V1 的权重
会互相拒绝加载。

校验失败时训练/回放脚本会打印错误并返回非零退出码。单独检查：

```bash
"$PY" tools/modeling/check_checkpoint.py \
  --task Robotics-WheelLegged-V1-Flat-Play-v0 \
  --checkpoint pretrained/wheel_legged_v1_flat/model_299.pt
```

V2 只需换任务名和权重路径；V1/V2 指纹不同，权重会互相拒绝：

```bash
"$PY" tools/modeling/check_checkpoint.py \
  --task Robotics-WheelLegged-V2-Flat-Play-v0 \
  --checkpoint pretrained/wheel_legged_v2_flat/model_10000.pt
```

把 `model_299.pt` 和 `params/` 分开复制会触发“找不到 env.yaml”的拒绝；
这是有意的安全行为。华南虎原任务没有 profile，guard 会跳过它们。

## 6. 常用校验工具

| 工具 | 用途 |
| --- | --- |
| `tools/modeling/validate_bundle.py` | 无需 Isaac 启动的包静态校验 |
| `tools/modeling/check_checkpoint.py` | 检查 checkpoint 是否匹配任务 profile |
| `tools/validation/test_checkpoint_guard.py` | guard 正/反/缺元数据单元测试 |
| `tools/validation/isaac_env_smoke.py` | Isaac 单/多环境、自动重置和状态有限性 smoke |
| `tools/modeling/fix_wheel_legged_frames.py` | 已知几何帧偏移修复（可重入） |
| `tools/modeling/new_model_version.py` | 从旧包复制唯一 profile 的新版本 |
| `tools/modeling/update_manifest_hashes.py` | 资产变动后刷新清单哈希 |

验收记录与已知限制见
[`docs/wheel_legged_validation_report.md`](./wheel_legged_validation_report.md)。
