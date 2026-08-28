# UR7e 数据采集与策略跟随

本目录现在分为两条链路：

1. `admittance_data_collection/`：原有导纳控制采数据链路。
2. `policy_following_scripts/`：后续策略输出后，机械臂按模型预测轨迹跟随移动的链路。

## 当前脚本归档结论

根目录下原来的脚本已经归档到 `admittance_data_collection/`。这些文件确实主要用于导纳采数据：

- `ur7e_send_joint_angles.script`：机器人端运行三轴平移导纳控制，读取力传感器、TCP 位姿和关节角，并把数据回传到工作站。
- `run_ur7e_joint_angle_stream.py`：工作站端发送 URScript，监听机器人连接，保存 `logs/admittance_collection/ur7e_session_*/ur7e_joint_force.txt`，并生成力和轨迹图。
- `plot_random_trajectory_windows.py`：从采集日志中抽取 TCP 轨迹窗口并画图，用于后续数据分析。
- `ur7e_socket_probe.script`：机器人到工作站 socket 连通性探测。

归档后的采集脚本仍可运行：

```bash
python admittance_data_collection/run_ur7e_joint_angle_stream.py
```

新日志按用途分类保存：

```text
logs/admittance_collection/  导纳采集数据
logs/policy_following/       策略跟随数据、推理轨迹和对比图
```

历史遗留的 `logs/ur7e_session_*` 和 `logs/ur7e_policy_session_*` 不会自动移动。

## 导纳采集链路

原导纳采集链路只控制 TCP 平移方向 `x/y/z`，姿态保持初始姿态。

导纳形式：

```text
M * Xdd + C * Xd = Fh
```

离散实现：

```text
Xdd = (Fh - C * Xd) / M
Xd  = Xd + Xdd * dt
X   = X + Xd * dt
```

然后生成目标 TCP 位姿：

```text
target_pose = initial_tcp_pose + X
target_q = get_inverse_kin(target_pose)
servoj(target_q)
```

这条链路保留原有力死区和平滑区机制，日志中同时保存原始标定后的力和经过死区平滑后的 `control_fx/control_fy/control_fz`。

## 策略跟随链路

新增目录：

```text
policy_following_scripts/
  run_ur7e_policy_following.py
  ur7e_policy_following.script
```

运行入口：

```bash
/home/rcir/miniconda3/envs/initentDiffusion/bin/python policy_following_scripts/run_ur7e_policy_following.py
```

系统默认 `python` 环境可能没有 `torch`，策略跟随链路建议使用上面的 `initentDiffusion` 环境运行。

每次运行会保存到：

```text
logs/policy_following/ur7e_policy_session_YYYYMMDD_HHMMSS/
```

包含：

```text
ur7e_policy_following.txt          每个 2 ms 控制点的实际 TCP、交互力、死区后力、实际发送的跟踪目标
ur7e_policy_predictions.txt        每次 DDIM 推理输出的完整 20 点未来轨迹
rejected_policy_predictions.txt    策略速度/位移等安全检查触发时被拦下的完整 200 ms 策略轨迹
ur7e_policy_initial_state.txt      初始关节角和 TCP 位姿
inference_200ms_tracking_comparison.png  随机 6 次推理切换后的 200 ms 实际轨迹、发送目标和策略目标对比图
policy_switch_target_jumps.txt      每次切换推理时策略目标相对上一发送目标的突变量
interaction_trajectory.png         全程 3D 轨迹和 XY 投影、TCP 位移和 200 ms 推理轨迹叠加、死区后交互力曲线
force_active_1s_delta_x_windows.png  力非零后随机 6 条 1s 窗口：相邻两帧 delta x、相对窗口起点 delta x、实际/预测 3D 轨迹和 XY 投影、对应死区后交互力、总力 F
```

所有包含 3D TCP 轨迹的图都会同时绘制 XY 平面投影。所有策略跟随图都会标出策略切换时刻：时间曲线使用竖向虚线，3D/XY 轨迹使用橙色或红色散点。

默认配置：

```text
UR7e IP:        192.168.56.101
URScript 端口: 30002
工作站监听端口: 50003
URScript 文件: policy_following_scripts/ur7e_policy_following.script
模型配置:       intent_diffusion_xPrediction/configs/default.yaml
checkpoint:     intent_diffusion_xPrediction/outputs/checkpoints 下修改时间最新的 epoch_*.pt，当前检测到 epoch_60.pt
控制周期:       2 ms，500 Hz
策略采样周期:   10 ms，每 5 个控制点取 1 个策略输入点
策略块长度:     200 ms，20 个策略点
重叠拼接:       50 ms，5 个策略点
推理发起间隔:   150 ms，约 6.67 Hz
servoj 参数:    lookahead_time = 0.03, gain = 1200
历史输入:       10 个策略点，100 ms
模型输出:       20 个策略点，200 ms
DDIM steps:     读取配置，当前为 1
```

### 信息传递框架

机器人端仍通过 socket 连接工作站端：

1. 工作站发送 URScript 到机器人。
2. URScript 启动后连接回工作站。
3. URScript 每 2 ms 发送一次 `DATA`，包含关节角、TCP 位姿、标定后的六维力/力矩、力偏置、经过死区平滑后的三轴控制力。
4. 工作站端每 5 个控制点取 1 个策略点，缓存最近 10 个策略点，把最近 100 ms 的三轴控制力和实际 TCP 位置送入模型。
5. 策略层每 150 ms 发起下一次推理，模型仍输出 200 ms 未来轨迹；新旧策略块在 50 ms 重叠区域内线性混合拼接，轨迹缓存与插值器把 10 ms 策略目标线性拆成 5 个 2 ms 路点。
6. 上位机在每条机器人 `DATA` 到来后立即回发当前 2 ms 插值路点；策略推理只更新轨迹缓存，不直接决定单次机器人关节伺服目标。
7. URScript 通信主循环只更新最新目标位移，机器人端独立运动线程持续构造目标 TCP 位姿，通过 `get_inverse_kin` 转成关节角，并用 `servoj` 做 500 Hz 高频跟踪，姿态保持初始姿态。

URScript 的 socket 读取不再使用无限阻塞的 `timeout=0`：当前为 1 ms 短超时。偶发未读到新路点时运动线程沿用上一目标继续 `servoj` 跟踪，连续约 50 ms 未收到上位机路点会触发 `HOST_COMMAND_TIMEOUT` 停机。

主动在 Python 端中断程序、Python 端触发安全停机、或 URScript 端触发安全错误时，工作站都会等待 URScript 停止跟踪线程、等待 2 s、`movej` 回到初始关节位置，并收到 `RETURNED_TO_INITIAL` 状态后再关闭连接。

传给策略的力是经过死区平滑后的 `control_fx/control_fy/control_fz`，不是未经死区处理的标定力。

### 推理与滚动跟踪时序

当前实现按以下规则调度：

- 人的控制力为 0 时，不经过网络模型，机器人保持当前实际 TCP 位置。
- 力在死区内时，`control_fx/control_fy/control_fz` 全为 0，不启动策略推理；工作站回发当前实际 TCP 相对初始 TCP 的位移作为保持目标，因此不会因为全零输入下的模型非零输出而移动。
- 控制力连续非零满 100 ms 后，读取最近 100 ms 的力和实际 TCP 位置信息，启动一次 DDIM 推理。
- 推理在常驻后台线程执行，启动时会先 warmup，避免每轮新建线程造成 CUDA 冷启动延迟；不阻塞 2 ms 控制循环和机器人端安全检测。
- 在线推理使用 `torch.inference_mode()` 和固定输入 buffer 复用，减少每次推理的 Python/PyTorch 分配开销；如需尝试 PyTorch 编译优化，可运行时增加 `--compile-model`。
- 模型输出未来 20 个点，即 200 ms 的位置序列。
- 每轮策略块包含 20 个 10 ms 点，即 200 ms 轨迹；默认 `--overlap-ms 50`，所以当前块执行到第 15 个策略点后就用最新的 100 ms 历史启动下一次推理。
- 新推理结果接入后，前 5 个 10 ms 点作为重叠拼接区域：旧策略剩余目标和新策略目标按线性权重混合，减少切换处速度突变。
- 新推理结果到达时，根据推理实际占用的 10 ms tick 数跳过已经过期的未来点。例如 90 ms 启动推理、100 ms 前拿到结果，则从未来第 2 个点开始跟踪，即 20-110 ms；如果 100 ms 时还没拿到结果并继续跟踪旧预测的 110 ms 点，则新结果到达后从未来第 3 个点开始，即 30-110 ms。
- 新推理结果接入时，未来 delta x 会以当时最新的 `sent command` 期望位置作为起点重新累加，保证期望位置连续；已经跳过的过期 delta 不会叠加到新轨迹基准里。
- 下一段跟踪使用第二次推理的新 200 ms 轨迹，不接着使用第一次推理剩余的后段轨迹。

## 安全保护

策略跟随链路保留并新增以下保护：

- URScript 端保留实际 TCP 速度上限 `tcp_speed_limit = 0.85 m/s`。
- URScript 端检查收到的策略 `dx/dy/dz` 相邻命令速度，超过 `max_command_linear_speed = 0.8 m/s` 会停机并发送 `POLICY_DELTA_SPEED_LIMIT`。
- URScript 端检查策略位移幅值，超过 `max_command_displacement = 0.8 m` 会停机并发送 `POLICY_DISPLACEMENT_LIMIT`。
- Python 端在发送命令前也检查策略 `delta x` 序列速度，默认上限 `--max-policy-linear-speed 0.8`。

保护逻辑按越界停机处理，不对策略轨迹做压缩或平滑。
