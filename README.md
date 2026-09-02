# UR7e Shared Autonomy Project

本项目围绕 UR7e 机械臂的人机共享控制实验，包含数据采集、人的意图轨迹扩散预测、目标推断、目标条件机器人轨迹扩散策略，以及在线运行框架。

当前仓库已经从早期的“导纳采集 + 策略跟随”脚本，扩展为三类模型模块和一个系统级 runtime。根目录 README 只做总览和入口导航；每个模块的训练细节以模块内 README 和配置文件为准。

## 项目结构

```text
Ur7e/
├── admittance_data_collection/       # UR7e 导纳控制采集链路
├── policy_following_scripts/         # 旧版 Module 1 策略跟随实验链路
├── intent_diffusion_xPrediction/     # Module 1: 力历史 -> 人未来位移扩散预测
├── goal_inference_module2/           # Module 2: Module 1 预测轨迹 + 候选目标方向 -> 目标概率
├── robot_goal_diffusion_module3/     # Module 3: 历史机器人位移 + 目标相对位置 -> 机器人未来位移
├── intent_shared/                    # 跨模块复用代码，主要是 Module 1 加载和 DDIM 推理桥接
├── shared_autonomy_runtime/          # 在线系统入口，当前机器人控制仍为纯导纳，Module 1/2 旁路观测
├── ros_remote_moveit/                # ROS2 / MoveIt 远程控制记录
├── third_party/URScript_Examples/    # Universal Robots 官方 URScript 示例子模块
├── logs/                             # 早期采集和策略跟随日志
├── DIFFUSION_NETWORK_STRUCTURE.md    # Module 1 网络结构检查记录
└── PROJECT_MEMORY.md                 # 项目过程记录
```

## 总体数据流

```text
UR7e 导纳控制采集
  -> goal_inference_module2/data/raw_admittance/target_*/segment_*.txt
  -> Module 1 训练: force/control force history -> future human delta x
  -> Module 2 训练: Module 1 predicted trajectory + candidate goal direction -> goal probability
  -> Module 3 训练: robot delta x history + goal-relative condition -> future robot delta x
  -> shared_autonomy_runtime 在线运行
```

当前 `shared_autonomy_runtime` 的 Stage 1 策略是：

```text
robot_command = admittance_command
```

也就是说，真实机器人仍由导纳控制直接驱动；Module 1、Module 2 和 `GoalBeliefTracker` 只做在线观测与日志记录，尚未接管机器人控制。Module 3 接入和权限仲裁接口已经预留，但不是当前默认闭环控制路径。

## 模块说明

### 1. 导纳数据采集

目录：`admittance_data_collection/`

主要入口：

```bash
python admittance_data_collection/run_ur7e_joint_angle_stream.py
```

默认参数：

```text
UR7e IP:        192.168.56.101
URScript port:  30002
listen port:    50002
URScript:       admittance_data_collection/ur7e_send_joint_angles.script
log dir:        goal_inference_module2/data/raw_admittance
```

一次运行会创建一个 `target_YYYYMMDD_HHMMSS/` 目录，每段 force-active 示教保存为一个 `segment_*.txt`。默认记录并使用经过死区和平滑区处理后的导纳控制力：

```text
control_fx_N, control_fy_N, control_fz_N
```

原始标定后的 `fx_N/fy_N/fz_N/tx_Nm/ty_Nm/tz_Nm` 保留为诊断量。

常用参数：

```bash
python admittance_data_collection/run_ur7e_joint_angle_stream.py \
    --target-id target_test \
    --log-dir goal_inference_module2/data/raw_admittance
```

随机窗口可视化：

```bash
python admittance_data_collection/plot_random_trajectory_windows.py \
    --log path/to/ur7e_joint_force.txt
```

### 2. Module 1: 人意图轨迹扩散预测

目录：`intent_diffusion_xPrediction/`

功能：

```text
force history + force delta history -> future Cartesian delta trajectory
```

当前默认配置在 `intent_diffusion_xPrediction/configs/default.yaml`：

```text
sample rate:      100 Hz
history steps:    50
prediction steps: 60
force dim:        3
trajectory dim:   3
condition encoder: SimpleTCN, 128 channels
condition dim:    6400
diffusion target: x0
DDIM steps:       1
```

常用命令：

```bash
cd intent_diffusion_xPrediction
python scripts/preprocess_logs_100hz.py
python scripts/train.py
python scripts/train.py --resume-latest --additional-epochs 20
python scripts/infer_ddim.py --checkpoint outputs/checkpoints/epoch_100.pt
python scripts/visualize.py
```

如果需要以优化后的 action 作为训练目标：

```bash
python scripts/optimize_all_action_trajectories.py
python scripts/train.py --use-optimized-actions
```

更细的网络结构和张量接口见 `DIFFUSION_NETWORK_STRUCTURE.md`。注意该文档是一次检查记录；默认运行参数请优先看当前 `configs/default.yaml`。

### 3. Module 2: 目标推断

目录：`goal_inference_module2/`

功能：

```text
Module 1 predicted trajectory + candidate goal unit direction -> instant goal probability
```

Module 2 通过 `intent_shared/module1_bridge.py` 加载冻结的 Module 1，生成未来轨迹，再对每个候选目标方向打分。`GoalBeliefTracker` 不参与训练，只在线做概率 EMA：

```text
b_t = (1 - alpha) b_{t-1} + alpha p_t
```

默认配置：`goal_inference_module2/configs/goal_inference.yaml`

数据默认位置：

```text
goal_inference_module2/data/raw_admittance/
├── goal_coordinates.json
└── target_*/segment_*.txt
```

常用命令：

```bash
cd goal_inference_module2
python scripts/build_goal_dataset.py --config configs/goal_inference.yaml
python scripts/train_goal_inference.py --config configs/goal_inference.yaml
python scripts/train_goal_inference.py --config configs/goal_inference.yaml --rebuild-cache
python scripts/eval_goal_inference.py --config configs/goal_inference.yaml --checkpoint outputs/goal_checkpoints_simple_v1/goal_epoch_95.pt --split test
python scripts/calibrate_goal_inference.py --config configs/goal_inference.yaml --checkpoint outputs/goal_checkpoints_simple_v1/goal_epoch_95.pt
```

快速小缓存训练：

```bash
python scripts/train_goal_inference.py \
    --config configs/goal_inference_smoke.yaml \
    --rebuild-cache \
    --max-cache-samples-per-split 128
```

### 4. Module 3: 目标条件机器人轨迹扩散

目录：`robot_goal_diffusion_module3/`

功能：

```text
[Delta X_history, G - X_history] -> SimpleTCN -> Conditional 1D U-Net -> Delta X_future
```

Module 3 训练时不调用 Module 1 或 Module 2。它直接读取 Module 2 的完整 raw admittance demonstrations，并使用 `goal_coordinates.json` 中的真实目标位置。

默认配置：`robot_goal_diffusion_module3/configs/default.yaml`

关键默认值：

```text
history steps:    50
prediction steps: 60
sample rate:      100 Hz
input dim:        6
condition dim:    6400
normalization:    std_only
diffusion target: x0
DDIM steps:       1
```

常用命令：

```bash
cd robot_goal_diffusion_module3
python scripts/build_dataset.py --config configs/default.yaml
python scripts/train.py --config configs/default.yaml
python scripts/eval.py --config configs/default.yaml --checkpoint outputs/checkpoints/best.pt --split test
```

快速 smoke run：

```bash
cd robot_goal_diffusion_module3
python scripts/train.py --config configs/smoke.yaml --build-cache
python scripts/eval.py --config configs/smoke.yaml --checkpoint outputs/checkpoints_smoke/best.pt --split test
```

### 5. 在线共享自主 runtime

目录：`shared_autonomy_runtime/`

统一入口：

```bash
python shared_autonomy_runtime/scripts/run_online_system.py \
    --config shared_autonomy_runtime/configs/online_eval.yaml
```

dry run：

```bash
python shared_autonomy_runtime/scripts/run_online_system.py \
    --config shared_autonomy_runtime/configs/online_eval.yaml \
    --dry-run
```

绘制已有 session：

```bash
python shared_autonomy_runtime/scripts/plot_online_session.py \
    --session shared_autonomy_runtime/outputs/session_YYYYMMDD_HHMMSS
```

当前在线数据流：

```text
UR7e/admittance controller
  -> RealtimeBuffer
  -> Module 1
  -> Module 2
  -> GoalBeliefTracker
  -> online belief logs
```

运行前需要检查 `shared_autonomy_runtime/configs/online_eval.yaml`：

```yaml
candidate_goals:
  goals:
    - id: target_...
      position: [x, y, z]

module2:
  checkpoint: path/to/goal_epoch_x.pt
```

如果候选目标坐标为 `null`，真实机器人模式会拒绝启动。

### 6. 旧版策略跟随链路

目录：`policy_following_scripts/`

这是 Module 1 输出轨迹直接驱动 UR7e 跟随的实验链路，独立于当前 `shared_autonomy_runtime`。

推荐使用包含 `torch` 的环境运行：

```bash
/home/rcir/miniconda3/envs/initentDiffusion/bin/python \
    policy_following_scripts/run_ur7e_policy_following.py
```

默认日志：

```text
logs/policy_following/ur7e_policy_session_YYYYMMDD_HHMMSS/
```

保留的关键保护包括 TCP 速度上限、策略命令速度上限、策略位移幅值上限和 host command timeout。该链路会把模型输出作为机器人目标发送，运行风险高于当前 Stage 1 runtime。

## 环境依赖

建议 Python 3.10+，并使用已有的 conda 环境：

```bash
/home/rcir/miniconda3/envs/initentDiffusion/bin/python
```

Module 1 依赖：

```bash
pip install -r intent_diffusion_xPrediction/requirements.txt
```

Module 3 依赖：

```bash
pip install -r robot_goal_diffusion_module3/requirements.txt
```

Module 2 和 runtime 复用 Module 1/3 的常见依赖，主要包括 `numpy`、`torch`、`pyyaml`、`matplotlib`、`pandas`、`scipy`、`tqdm`、`scikit-learn`。

如果首次克隆仓库，需要初始化 URScript 示例子模块：

```bash
git submodule update --init --recursive
```

## 测试

当前包含 Module 2 和 Module 3 的单元测试：

```bash
pytest goal_inference_module2/tests
pytest robot_goal_diffusion_module3/tests
```

也可以一次运行：

```bash
pytest goal_inference_module2/tests robot_goal_diffusion_module3/tests
```

## 数据与输出目录

```text
goal_inference_module2/data/raw_admittance/     目标示教原始数据
goal_inference_module2/outputs/                 Module 2 cache/checkpoints/logs/eval
intent_diffusion_xPrediction/data/              Module 1 raw/processed/optimized 数据
intent_diffusion_xPrediction/outputs/           Module 1 checkpoints/logs/figures/eval
robot_goal_diffusion_module3/data/cache/        Module 3 训练缓存
robot_goal_diffusion_module3/outputs/           Module 3 checkpoints/logs/eval/figures
shared_autonomy_runtime/outputs/                在线 session 输出
logs/admittance_collection/                     早期导纳采集日志
logs/policy_following/                          旧版策略跟随日志
```

大的 `.npz` 缓存、模型 checkpoint 和 TensorBoard event 文件通常不适合作为文档入口阅读。梳理项目时优先看 `configs/`、`scripts/`、`src/` 和模块 README。

## 真实机器人运行安全

真实 UR7e 运行前请确认：

- 机器人 IP、端口、工作站监听地址与 Polyscope 网络配置一致。
- URScript 文件与当前 Python 入口匹配。
- 力传感器标定、TCP、工具重量、工作空间和急停条件已经确认。
- `candidate_goals` 坐标处于同一个 base 坐标系。
- 当前控制模式是否会直接向机器人发送模型策略目标。

风险从低到高大致为：

```text
dry-run
  < 导纳采集
  < shared_autonomy_runtime Stage 1: 纯导纳控制 + 模型旁路观测
  < policy_following_scripts: Module 1 策略目标直接跟随
  < 未来 Module 3 / authority arbitration 闭环控制
```

运行真实机器人脚本时，优先小范围、低速、空载测试，并确保现场有人可以立即急停。

## 推荐阅读顺序

1. 本 README：理解项目分层和入口。
2. `shared_autonomy_runtime/README.md`：理解当前在线系统状态。
3. `goal_inference_module2/README.md`：理解目标推断数据和信念更新。
4. `robot_goal_diffusion_module3/README.md`：理解目标条件机器人策略。
5. `DIFFUSION_NETWORK_STRUCTURE.md`：查看 Module 1 网络结构检查记录。
