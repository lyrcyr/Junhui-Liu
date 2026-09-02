# Shared Autonomy Runtime

`shared_autonomy_runtime/` is the system-level online entry point for the UR7e
shared-autonomy stack. It is intentionally outside `goal_inference_module2/`.

Stage 2 runs online shared position control while keeping the existing safety
envelope at 1.0 m/s.

```text
robot_command = admittance_command
```

Belief only updates while the human is leading target inference. Once an active
goal has been committed and Module 3 starts, belief is frozen until a full human
override clears the goal and resets belief to uniform.

## Current Data Flow

```text
UR7e
  |
  | position target stream
  v
Host Stage 2 Controller
  |
  +--> WARMUP / HUMAN_GUIDED / FRESH_HUMAN_WINDOW:
  |       robot_command = admittance_command
  |
  +--> SHARED_CONTROL:
  |       Delta X_cmd = alpha_H Delta X_H + alpha_R Delta X_R
  |
  +----------------------------> URScript position tracking
  |
  +--> sensor/state stream
          |
          v
     RealtimeBuffer
          |
          v
     Module 1
          |
          +--> predicted human trajectory deltas
          |
          v
     Module 2
          |
          v
      instant goal probability
          |
          v
      GoalBeliefTracker
          |
          v
      online belief
          |
          +--> Goal Lock or Human Release Commit
                    |
                    v
                 Module 3
                    |
                    v
                 Module 4 authority
```

## State Semantics

```text
WARMUP
  -> HUMAN_GUIDED
  -> GOAL_COMMITTED_PENDING_M3
  -> SHARED_CONTROL
  -> FRESH_HUMAN_WINDOW
  -> HUMAN_GUIDED
```

`GOAL_LOCKED_PENDING_M3` remains as a code-compatible enum alias, but the
runtime state value is now `GOAL_COMMITTED_PENDING_M3`. That state means an
`active_goal` has been chosen, either by high-confidence belief lock or by human
release commit, and the first legal Module 3 plan is still pending.

Belief is responsible only for human-guided target estimation. Goal Lock means
`max(belief) > 0.90` and commits the top-1 goal with
`goal_commit_reason = belief_lock`.

Human Release Commit means the human has already provided valid interaction,
there has been at least one valid Module 2 belief update, and the deadbanded
control force stays at or below 2 N for 100 ms. If belief has a finite,
normalized, non-tied top-1 value below the lock threshold, that current top-1
goal becomes `active_goal` with `goal_commit_reason = human_release`.

Module 3 uses `active_goal_position`, not `locked_goal_position`, because a
human-release commit intentionally has no locked goal. Both commit paths use the
same Module 3 safety pipeline: checkpoint normalization, denormalized delta
output, latency compensation, re-anchor, overlap/bridge, raw policy speed check,
command displacement check, and shared command speed check.

Module 3 is launched immediately after a goal commit. Once the first valid plan
is loaded, the state changes from `GOAL_COMMITTED_PENDING_M3` to
`SHARED_CONTROL`. The 400 Hz robot command stream is decimated to the configured
100 Hz observer rate before feeding Module 1/2/3 histories, matching the Module
3 training sample period.

During shared control the runtime keeps executing the active Module 3 plan while
the next inference is pending. When a new result returns, it is held until the
next 10 ms Module 3 policy boundary, then loaded using the expected command
trajectory as the anchor rather than noisy or lagged actual TCP feedback. The
new plan is built as `anchor + cumsum(pred_delta[offset:])`, where `offset`
accounts for inference latency. If an old plan still has future targets, the
first `module3.plan_overlap_ms` of the new plan is blended with that old expected
target sequence. This mirrors the rolling deployment behavior in
`policy_following_scripts/run_ur7e_policy_following.py`.

The runtime does not overwrite the active Module 3 plan at every 20 Hz inference
tick; it refreshes only when the remaining plan length is at or below
`module3.plan_refresh_remaining_steps` (default 20 steps, about 0.2 s at the
100 Hz Module 3 trajectory rate). This avoids repeatedly re-planning from a
nearly stationary post-release TCP history, which can make the robot policy
output collapse to tiny velocities and appear to stop after human release or
belief lock.

Module 4 is responsible for control authority during execution of the same
active goal. Moderate disagreement (`C < 10 N`) only changes
`alpha_H / alpha_R`; it does not unlock the goal, resume Module 1/2, or update
belief. A single `C >= 10 N` update immediately gives the human full command
authority through the smoothstep formula, but it does not clear the goal. Full
Human Override requires 3 consecutive 20 Hz updates with `C >= 10 N`; only then
the runtime cancels Module 3, invalidates pending Module 3 results by generation
ID, clears active/locked goals, resets belief to uniform, and collects a fresh
500 ms pure-human window before Module 1/2 resume.

## Files

```text
shared_autonomy_runtime/
├── README.md
├── configs/
│   └── online_eval.yaml
├── scripts/
│   ├── run_online_system.py
│   └── plot_online_session.py
├── src/
│   ├── __init__.py
│   ├── inference_pipeline.py
│   ├── runtime_state.py
│   ├── realtime_buffer.py
│   └── session_logger.py
├── outputs/
├── figures/
└── logs/
```

`scripts/run_online_system.py` is the unified online entry point. Future Module 3
and authority arbitration should be attached here rather than through a second
runtime.

`src/inference_pipeline.py` owns:

```text
Module 1 -> Module 2 -> GoalBeliefTracker
```

It already reserves `"module3": None` and `RobotPolicyInterface` for later robot
policy integration.

`src/realtime_buffer.py` stores the latest force, force delta, TCP position, and
timestamps. It reports `WARMUP` until `history_steps` samples are available.

`src/runtime_state.py` defines:

```text
WARMUP
HUMAN_GUIDED
GOAL_COMMITTED_PENDING_M3
SHARED_CONTROL
FRESH_HUMAN_WINDOW
SAFE_STOP
SAFE_RETURN
TERMINATED
```

`GOAL_LOCKED_PENDING_M3` is kept as a compatibility alias for
`GOAL_COMMITTED_PENDING_M3`.

`src/session_logger.py` creates one output directory per run and writes metadata,
CSV logs, timing summary, and copied goal/config metadata.

## Configuration

Before real robot mode, fill:

```yaml
candidate_goals:
  goals:
    - id: G1
      position: [x, y, z]
```

If any candidate goal position is `null`, real robot mode fails with:

```text
Candidate goal positions are not configured.
```

Also set:

```yaml
module2:
  checkpoint: path/to/goal_epoch_x.pt
```

`module1.checkpoint: null` means the latest `epoch_*.pt` under Module 1
checkpoints is used.

The current real-robot config is filled for the 2026-08-28 three-goal dataset:

```yaml
module2:
  checkpoint: goal_inference_module2/outputs/goal_checkpoints/goal_epoch_100.pt

candidate_goals:
  goals:
    - id: target_20260828_195610
      position: [0.389842, -0.181493057, 0.060732]
    - id: target_20260828_202030
      position: [0.38646069, 0.103086897, 0.069517828]
    - id: target_20260828_204253
      position: [0.498292906, 0.005420219, 0.074507094]
```

## Real-Robot Safety

Stage 2 uses the existing policy-following URScript position target interface:

```yaml
robot:
  script: policy_following_scripts/ur7e_policy_following.script
  return_to_initial: true
  return_timeout_s: 20
```

The active protection profile remains:

```text
max_command_linear_speed = 1.0
max_command_displacement = 0.8
tcp_speed_limit = 1.0
stop_acceleration = 0.25
```

Stage 2 的人导纳链路已对齐之前采集脚本
`admittance_data_collection/ur7e_send_joint_angles.script` 的主要手感参数：

```text
sample_frequency / command_rate_hz = 400.0
calibration_duration = 3.0
force_deadband = 3
force_smoothband = 1.0
scale_mass = 1.5
scale_damping = 1.5
mass = [8.0, 8.0, 8.0]
damping = [140.0, 140.0, 140.0]
servo_lookahead_time = 0.1
servo_gain = 300
```

## Run

Real robot mode:

```bash
python shared_autonomy_runtime/scripts/run_online_system.py \
    --config shared_autonomy_runtime/configs/online_eval.yaml
```

Dry run:

```bash
python shared_autonomy_runtime/scripts/run_online_system.py \
    --config shared_autonomy_runtime/configs/online_eval.yaml \
    --dry-run
```

Plot an existing session:

```bash
python shared_autonomy_runtime/scripts/plot_online_session.py \
    --session shared_autonomy_runtime/outputs/session_xxx
```

## Session Output

Each run writes:

```text
shared_autonomy_runtime/outputs/session_YYYYMMDD_HHMMSS/
├── metadata.yaml
├── inference_log.csv
├── timing_summary.json
├── goal_config.yaml
├── online_eval_config.yaml
└── goal_probability_belief.png
```

## 人机融合机制说明

Stage 2 不是一启动就让机器人策略接管。启动后的状态顺序是：

```text
WARMUP -> HUMAN_GUIDED -> GOAL_COMMITTED_PENDING_M3 -> SHARED_CONTROL
```

在 `WARMUP`、`HUMAN_GUIDED`、`GOAL_COMMITTED_PENDING_M3` 和
`FRESH_HUMAN_WINDOW` 中，实际发送给 URScript 的命令都是人的导纳策略：

```text
robot_command = admittance_command
alpha_H = 1, alpha_R = 0
```

只有当 Module 1/2 已经推断并提交一个 `active_goal`，并且 Module 3 第一条可用
机器人计划通过速度/位移安全检查后，状态才会进入 `SHARED_CONTROL`。这时每个控制
tick 使用：

```text
Delta X_cmd = alpha_H * Delta X_H + alpha_R * Delta X_R
```

其中 `Delta X_H` 是主机端导纳积分器由当前人力算出的位移增量，
`Delta X_R` 是 Module 3 目标条件机器人策略的位移增量。Module 4 根据人力和机器人
未来运动方向的不一致程度计算 `alpha_H / alpha_R`：不一致越大，人权重越高；连续
满不一致会触发 full override，清空当前目标并重新进入纯人控制窗口。

如果刚开始运行就有轻微卡顿，按当前逻辑通常不是机器人策略抢权导致的，因为还没有
进入 `SHARED_CONTROL`。更可能的原因包括：

- Stage 2 使用 500 Hz 主机位置流，导纳控制从 URScript 内部实时环迁到了
  Python/socket 闭环，调度抖动会比纯 URScript 导纳更明显。
- 启动早期 Module 1/2/3、CUDA 或 checkpoint 加载可能占用 CPU/GPU/内存带宽。
- 导纳积分器在 `init` 后从零速度开始，第一次受到非零人力时会有离散积分启动感。
- 日志线程和安全检查现在与控制线程并行运行，机器负载高时会放大初始几百毫秒的抖动。

为便于复盘，Stage 2 现在每个传感样本都会写入 `inference_log.csv`，即使还没有
Module 2 或 Module 3 输出。退出程序、Ctrl+C 或安全异常都会在 `finally` 中保存
metadata、timing summary，并调用绘图脚本。`goal_probability_belief.png` 的时间轴
从人的控制力第一次非零的时刻开始，包含目标瞬时概率、belief、交互力、三路速度、
共享控制权重、共享控制不一致量和推理延迟。

速度诊断字段包括：

```text
human_policy_speed_m_s
robot_policy_speed_m_s
blended_command_speed_m_s
human_policy_delta_norm_m
robot_policy_delta_norm_m
blended_command_delta_norm_m
command_dt_s
actual_host_dt_s
plan_cursor
next_plan_cursor
segment_index
segment_fraction
source_segment_speed_m_s
interpolation_dt_s
command_mode
```

当出现速度或位移安全异常时，终端会打印最近一次命令诊断，例如
`human_policy_speed`、`robot_policy_speed` 和 `blended_command_speed`。如果
Module 3 原始计划本身超速，`metadata.yaml` 还会记录
`last_module3_speed_diagnostics`，用于判断问题来自人导纳策略、机器人策略，还是融合
后的命令。
