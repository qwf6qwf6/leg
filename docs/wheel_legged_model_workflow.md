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

推荐先复制 v1，再在新目录中改；不要原地覆盖 v1。

```bash
cd "$REPO"
/home/user/桌面/leg/isaac51/venv/bin/python tools/modeling/new_model_version.py \
  --source source/agent_world/agent_world/assets/robots/wheel_legged/v1 \
  --name v2
```

脚本会复制目录，并把 `profile_id`、`task_prefix`、`version` 改成唯一值：

```text
wheel_legged_v2
Robotics-WheelLegged-V2
```

复制的资产哈希仍与旧资产相同，所以先不改模型时包是有效的；替换资产后再
执行下面的步骤。

### 2.2 替换 CAD 导出

用新 URDF、`meshes/`、MJCF 替换 v2 中同名文件。如果新旧 URDF 的文件名不同，
同时更新 `manifest.yaml` 的 `asset.urdf` / `asset.usd` / `asset.mjcf`。

### 2.3 修复几何帧（仅当交付导出仍带有该固定偏移时）

```bash
"$PY" tools/modeling/fix_wheel_legged_frames.py --asset-dir \
  source/agent_world/agent_world/assets/robots/wheel_legged/v2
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
  "$REPO/source/agent_world/agent_world/assets/robots/wheel_legged/v2/wheel_legged.urdf" \
  "$REPO/source/agent_world/agent_world/assets/robots/wheel_legged/v2/usd/wheel_legged.usd" \
  --headless --joint-stiffness 0.0 --joint-damping 0.05 --joint-target-type none
```

不要加 `--merge-joints`，不要把 base 固定；执行器由环境配置施加。转换输出
应包含 `usd/wheel_legged.usd` 和 `usd/configuration/` 分层文件。

### 2.5 更新清单哈希并校验

```bash
cd "$REPO"
"$PY" tools/modeling/update_manifest_hashes.py --bundle \
  source/agent_world/agent_world/assets/robots/wheel_legged/v2
"$PY" tools/modeling/validate_bundle.py --bundle \
  source/agent_world/agent_world/assets/robots/wheel_legged/v2
```

静态校验检查哈希、拓扑、关节名、总质量、闭环残差、轮碰撞体对齐和明显
惯量/质心异常。惯量/质心异常当前是警告，不是自动修复；接入新模型时需要
人工检查警告，尤其是子装配体帧。

### 2.6 运行环境 smoke 测试

```bash
cd "$REPO"
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  tools/validation/isaac_env_smoke.py --profile wheel_legged_v2 \
  --num_envs 16 --steps 200 --action-mode zero --command-scale 0.0 --headless
```

再用随机动作和更多环境数检查一次：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  tools/validation/isaac_env_smoke.py --profile wheel_legged_v2 \
  --num_envs 256 --steps 100 --action-mode random --headless
```

若零动作、零指令下出现终止，不要开始训练；先查初始姿态、碰撞和惯量。
随机动作下出现少量终止并自动重置是正常的。

### 2.7 短训/回放，然后提交

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/rsl_rl/train_compat.py \
  --task Robotics-WheelLegged-V2-Flat-v0 --num_envs 256 --headless --max_iterations 300
```

用新任务名做一次短训，确认回合长度和奖励有变化后，再把改版资产、清单和
验证结果 commit/push。需要保留旧权重时，让旧版本留在旧目录；checkpoint
guard 会根据指纹拒绝跨版本加载。

## 3. 切换模型与回放

切换就是选择对应的任务名，不需要改代码：

```bash
# 新模型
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
和自研轮腿 v1 任务；纯华南虎 V14 基线保存在 `scut-v14-baseline` 分支和
`baseline-scut-v14-runnable` 标签中，可随时对照。

## 4. 训练、续训与回放

训练命令里任务名选 profile，其余参数沿用原训练脚本：

```bash
cd "$REPO"
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/rsl_rl/train_compat.py \
  --task Robotics-WheelLegged-V1-Flat-v0 --num_envs 256 --headless \
  --max_iterations 20000
```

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
分组/符号/默认位。**修改模型资产或动作映射会改变指纹**；只调奖励、指令
范围、PD 增益等训练配置不会改变指纹，但这类改动应按项目版本管理习惯
记录，必要时也要开新 profile 版本。

校验失败时训练/回放脚本会打印错误并返回非零退出码。单独检查：

```bash
"$PY" tools/modeling/check_checkpoint.py \
  --task Robotics-WheelLegged-V1-Flat-Play-v0 \
  --checkpoint pretrained/wheel_legged_v1_flat/model_299.pt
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
