# Wheelbipe V14 平地 26k 基线权重

这份权重是接入我们自己的轮腿模型之前，华南虎 V14 开源工程在当前 Linux 环境下
实际训练并回放验证过的版本，用于改造后的回归对比。

| 文件 | 说明 |
| --- | --- |
| `model_26000.pt` | 26000 次迭代的 RSL-RL checkpoint |
| `policy_wheelbipe_26k.onnx` | 同一 checkpoint 导出的 MuJoCo sim2sim 策略 |

对应的训练任务：`Robotics-Wheelbipe-V14-Flat-v0`

对应的回放任务：`Robotics-Wheelbipe-V14-Flat-Play-v0`

回放示例（仓库根目录执行）：

```bash
PYTHONPATH=$PWD OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
  ~/桌面/leg/isaac51/venv/bin/python scripts/rsl_rl/play_compat.py \
  --task Robotics-Wheelbipe-V14-Flat-Play-v0 --num_envs 1 --headless \
  --checkpoint pretrained/wheelbipe_v14_flat_26k/model_26000.pt
```

这是改造前的基线，不应被新车任务修改覆盖。
