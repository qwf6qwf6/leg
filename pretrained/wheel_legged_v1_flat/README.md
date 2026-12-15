# wheel_legged_v1_flat — 300 次短训权重

这是自研轮腿 v1 平地任务的第一版权重，仅用于验证接入、训练、续训和回放
链路。**它不是充分收敛、可直接上车的最终控制器**：只训练了 300 次迭代。

> **后续状态（2026-12-16）**：从本权重继续训练 6000 轮后，实际速度跟踪仍
> 几乎为零；根因是 V1 缺少气弹簧支撑（轮子不能稳定承重）。带 350 N/腿
> 气弹簧和 29 维观测的 V2 已完成训练并提供了最终速度/转向响应，见
> `pretrained/wheel_legged_v2_flat/`。本目录权重只作为 V1 链路验证与对照保留。

| 项目 | 值 |
| --- | --- |
| 文件 | `model_299.pt`（300 次迭代，迭代编号 0–299） |
| 配置 | `params/env.yaml`、`params/agent.yaml` |
| profile | `wheel_legged_v1` |
| 模型指纹 | `047fae60365f7cb98b5a08c876248507c72f25a3b00a98812850ebf9eb6d4494` |
| 训练任务 | `Robotics-WheelLegged-V1-Flat-v0` |
| 并行环境 | 256 |
| 迭代数 | 300（`num_steps_per_env=24`） |
| 总 timesteps | 1,843,200 |
| 末轮平均总奖励 | 3747.40 |
| 末轮平均回合长度 | 999.00 / 999（达到回合上限） |

训练命令（在项目根目录执行，需 Isaac Sim 环境）：

```bash
cd "$HOME/桌面/leg/isaac/wheeled-legged_RL-main"
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
  "$HOME/桌面/leg/isaac51/venv/bin/python" -u scripts/rsl_rl/train_compat.py \
  --task Robotics-WheelLegged-V1-Flat-v0 \
  --num_envs 256 --headless --max_iterations 300
```

Isaac 回放：

```bash
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
  "$HOME/桌面/leg/isaac51/venv/bin/python" -u scripts/rsl_rl/play_compat.py \
  --task Robotics-WheelLegged-V1-Flat-Play-v0 --num_envs 1 --headless \
  --max_steps 100 --checkpoint pretrained/wheel_legged_v1_flat/model_299.pt
```

续训时 `--resume_training` 配合的 `--max_iterations` 表示**再训练多少次**
（与从头训练时表示目标总轮数不同）；例如
`--checkpoint pretrained/wheel_legged_v1_flat/model_299.pt --resume_training
--max_iterations 300` 会从迭代 300 继续到 599。训练脚本会新建一个带
`params/env.yaml` 的日志目录。

## 权重防错

训练/回放入口会对带 profile 的任务检查 checkpoint 所在训练目录的
`params/env.yaml`，比较 `profile_id` 和 `model_fingerprint`。因此：

- **请把 `model_299.pt` 和 `params/` 一起复制**，不要只拿一个 `.pt` 文件；
  否则校验会拒绝加载。
- 重命名/覆盖 `wheel_legged/v1` 的模型资产会使指纹变化，旧权重会被拒绝；
  需要保留旧权重时应新建模型版本并重新训练。
- 把华南虎 26k 权重传给轮腿任务任务会被拒绝（非零退出码）。

单独检查：

```bash
/home/user/桌面/leg/isaac51/venv/bin/python tools/modeling/check_checkpoint.py \
  --task Robotics-WheelLegged-V1-Flat-Play-v0 \
  --checkpoint pretrained/wheel_legged_v1_flat/model_299.pt
```

验收记录见 `docs/wheel_legged_validation_report.md`。
