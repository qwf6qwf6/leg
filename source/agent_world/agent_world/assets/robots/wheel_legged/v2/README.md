# wheel_legged v2 模型包

`profile_id: wheel_legged_v2` · 任务前缀 `Robotics-WheelLegged-V2` ·
任务 `Robotics-WheelLegged-V2-Flat-v0` / `Robotics-WheelLegged-V2-Flat-Play-v0`。

本目录是 `agent_world.robots` 管理的版本化资产包，运行时以
`manifest.yaml` 为唯一配置入口。V2 保持 V1 的 URDF/MJCF/USD 几何与惯量
不变，只增加气弹簧支撑和相应的训练高度区间；V1 目录未改动，旧任务与旧权重
仍可加载。具体流程见 `docs/wheel_legged_model_workflow.md`。

已训练权重和无头评测结果见
`pretrained/wheel_legged_v2_flat/`（`model_6000.pt`）。

## 文件

| 文件 | 说明 |
| --- | --- |
| `manifest.yaml` | 模型清单：资产哈希、结构期望、动作顺序/符号、执行器参数和指令范围 |
| `wheel_legged.urdf` | 修复几何帧后的 URDF，USD 的源文件 |
| `wheel_legged_mujoco.xml` | 修复后的被动 MuJoCo 模型（仅几何/关节，`nu=0`） |
| `meshes/` | 390 个 STL 视觉/碰撞网格 |
| `usd/` | 由修复后 URDF 重新转换的训练 USD |
| `usd/configuration/` | USD 转换器生成的分层资产（base/physics/robot/sensor） |

URDF 与 USD 的 SHA256 写在 `manifest.yaml` 的 `asset` 段，加载 profile 时
会校验；资产改了但没有更新清单会被拒绝。当前 USD 根文件
`usd/wheel_legged.usd` 只包含对 `configuration/` 的引用，和交付目录里原有的
旧 USD 不是同一份文件。

## 几何修复

交付 URDF/MJCF 中，visual/collision/geom 仍停在旧坐标系，而 link 和 joint
原点已经 rebase，二者固定相差
`[0.371560195, 0.0, -0.171893123] m`。如果不修复，轮子会绕错误的轮轴甩出。

`tools/modeling/fix_wheel_legged_frames.py` 只对 visual/collision 的
`origin xyz` 和 MJCF 的 geom `pos` 做这个平移，不动关节、惯量或网格顶点，
且可重复运行（检测到轮子碰撞体已经在轮心会跳过）。本包的 URDF/MJCF 已经
修复过，修复后的检查结果：

- 4 个 `loop_joint` 的零位闭环残差为 `0.000000 m`；
- 左右轮碰撞圆柱中心到轮体帧的距离分别约为 `8e-8 m` / `1e-8 m`；
- 两侧轮碰撞圆柱半径均为 `0.068 m`，与清单一致。

## 结构概览

- 19 个 rigid body（以 `base_link` 为根）；
- 18 个 tree joint（16 个可动 + 2 个固定弹簧座）+ 4 个 `loop_joint`，共
  22 个 USD joint；运行时 articulation 有 16 个关节；
- 4 个髋电机（每腿 `thigh` + `crank`）与 2 个轮电机主动，其余 8 个转动副
  被动；2 个气弹簧滑动副由环境通过独立的 spring actuator 施加支撑力，
  不是策略动作；
- 总质量 `10.0035 kg`；轮半径 `0.068 m`；轮距约 `0.445345 m`；
- 350 N/腿气弹簧支撑下、零髋目标的平衡高度约 `0.223 m`；清单的
  `initial_base_height=0.23 m`、`min_base_height=0.13 m`、
  `max_tilt_rad=0.55 rad` 是训练安全阈值。V1 的无弹簧零位高度为
  `0.1918 m`。

动作顺序固定为 4 髋 + 2 轮（共 6 维），环境按名字解析运行时关节，不依赖
USD 遍历顺序：

| 顺序 | 动作关节 | 组 | `sign` | 默认值 | URDF 轴 | 位置限位 |
| --- | --- | --- | ---: | ---: | --- | --- |
| 0 | `L_hip_thigh` | hip | +1 | 0 | +Y | ±3.2 rad |
| 1 | `L_hip_crank` | hip | +1 | 0 | +Y | ±3.2 rad |
| 2 | `R_hip_thigh` | hip | -1 | 0 | -Y | ±3.2 rad |
| 3 | `R_hip_crank` | hip | -1 | 0 | -Y | ±3.2 rad |
| 4 | `L_wheel_joint` | wheel | -1 | 0 | -Y | continuous |
| 5 | `R_wheel_joint` | wheel | +1 | 0 | +Y | continuous |

`R_knee_joint2`、`L_short1_joint` 等被动关节保留交付命名。V1 的观测是
25 维：速度/角速度/高度命令（3）、base 角速度（3）、重力方向（3）、
带符号髋位置（4）、带符号髋速度（4）、带符号轮速（2）、上一步动作（6）。
V2 在清单 `observation` 段打开 `base_lin_vel` 和 `base_height`，在这 25 维
之后追加 base 机体线速度（3 维，×0.5）和 base 相对场地实际高度（1 维），
共 29 维；V1 任务和旧权重的 25 维接口保持不变。

## 气弹簧支撑（V2 新增）

- 新车下位机固件 `leg_ac6/My_Code/Chassis_Code/src/vmc.c` 中当前生效的
  气弹簧模型为 `gas_springs.F=350N`（每条腿）；同文件还保留了线性曲线注释：
  0.23 m 时 0 N、0.15 m 时 350 N。
- 环境按 `manifest.yaml` 的 `spring` 段给 `L_spring_slide`、
  `R_spring_slide` 施加恒力 350 N，方向使弹簧伸长；开环实测可将 base 从
  无弹簧时的约 0.145 m 抬到约 0.223 m，轮心落到 0.068 m（轮半径）接地。
- 该常力近似已写入 profile 指纹，和 V1 权重不兼容；旧权重仍属于 V1。
- 气弹簧行程 ±0.40 m、髋关节限位 ±3.2 rad 仍是交付方占位值，尚未实车标定。

## 已知问题/限制（V2 继承自 V1）

- **关节限位是占位值**：髋 ±3.2 rad 不是标定结果；换模型前需要核对真实限位。
- **CAD 惯量/质心数据可疑**：静态校验会警告 `R_shank` 的惯量原点约在可见
  几何 AABB 外 `0.357 m`、`R_short1` 约 `0.103 m`。训练暂时沿用源数据；后续
  做模型升级时应从原始导出重算或修好子装配体帧。
- **没有执行器/策略的 MuJoCo 运行器**：MJCF 目前仅用于加载与结构核验，
  `nu=0`，不是 sim2sim 回放环境。
- **Play 的 ONNX/JIT 自动导出被兼容补丁关闭**：`play_compat.py` 针对
  rsl_rl 2.2.4 + Isaac Lab 2.3 会跳过导出；本包的训练/回放验证都在 Isaac 中
  完成，尚未提供新模型的 ONNX 或 sim2sim 策略。
- 运行时日志中的 “Not all actuators are configured! 8 != 16” 是预期告警：
  6 个主动关节 + 2 个气弹簧关节配置了执行器，其余 8 个可动关节为被动。

## 本版 USD 重新生成（需要显式修改模型时）

从仓库根目录、使用项目 Isaac Sim 环境：

```bash
export REPO="$HOME/桌面/leg/isaac/wheeled-legged_RL-main"
export ISAACLAB="$HOME/桌面/leg/isaac51/IsaacLab-2.3.2"
export PY="$HOME/桌面/leg/isaac51/venv/bin/python"

cd "$ISAACLAB"
env PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$PY" \
  scripts/tools/convert_urdf.py \
  "$REPO/source/agent_world/agent_world/assets/robots/wheel_legged/v2/wheel_legged.urdf" \
  "$REPO/source/agent_world/agent_world/assets/robots/wheel_legged/v2/usd/wheel_legged.usd" \
  --headless --joint-stiffness 0.0 --joint-damping 0.05 --joint-target-type none
```

转换后更新清单哈希并做静态校验：

```bash
cd "$REPO"
"$PY" tools/modeling/update_manifest_hashes.py --bundle \
  source/agent_world/agent_world/assets/robots/wheel_legged/v2
"$PY" tools/modeling/validate_bundle.py --bundle \
  source/agent_world/agent_world/assets/robots/wheel_legged/v2
```

`--merge-joints` 必须保持关闭（需要保留 16 个运行时关节），`base_link` 不能
固定；执行器刚度/阻尼由环境配置控制，不依赖 USD 转换器写入的 drive。

任务、训练、续训、切换和权重防错说明见
[`docs/wheel_legged_model_workflow.md`](../../../../../../../docs/wheel_legged_model_workflow.md)。
