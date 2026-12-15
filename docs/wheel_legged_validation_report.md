# wheel_legged v1 接入验收记录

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

## 5. 未完成/明确限制

- 300 次迭代是链路验证级短训，不是 20k 级别的收敛长训；
- 气弹簧未建模、关节/弹簧限位是交付占位值；
- `R_shank`/`R_short1` 等 CAD 惯量/质心异常仍是已知警告；
- 新模型没有 ONNX 导出、没有 MuJoCo 主动驱动/策略 sim2sim；
- v1 在验证后不应原地修改；改版请用 `new_model_version.py` 新建版本。
