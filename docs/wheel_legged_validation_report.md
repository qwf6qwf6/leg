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

### 5.4 下一步

- 以 V2 从零训练（1024 环境、headless、6000 轮、每 500 轮保存），
  训练结束后再做无头固定指令评测；训练结果和最终权重将在本记录后续更新。
- 两侧 350 N 常力是按当前固件生效代码取的近似；线性气弹簧曲线和实车标定
  仍是后续工作。V2 的 spring 执行器不改变 V1 的行为。

## 6. 未完成/明确限制

- 300 次迭代是链路验证级短训，不是 20k 级别的收敛长训；
- V1 气弹簧未建模；V2 目前使用固件中的 350 N/腿常力近似，尚未用实车曲线
  标定；关节限位和弹簧行程仍是交付占位值；
- `R_shank`/`R_short1` 等 CAD 惯量/质心异常仍是已知警告；
- 新模型没有 ONNX 导出、没有 MuJoCo 主动驱动/策略 sim2sim；
- v1 在验证后不应原地修改；改版请用 `new_model_version.py` 新建版本。
