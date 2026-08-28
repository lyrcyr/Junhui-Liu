# UR7e 机械臂 ROS 2 + MoveIt 远程控制流程

## 1. 网络配置

本流程中的网络参数如下：

| 设备         | IP 地址            |
| ---------- | ---------------- |
| UR7e 控制器   | `192.168.56.101` |
| Ubuntu 工作站 | `192.168.56.10`  |

两端子网掩码均设置为：

```text
255.255.255.0
```

确保 UR7e 控制柜与工作站通过网线连接，并且二者处于同一网段。如果没有改ip的话可以直接从第二步开始，如果改了的话，后面都要按照新的ip去写命令。

---

## 2. 测试网络连接

在工作站终端中执行：

```bash
ping 192.168.56.101
```

如果持续收到类似以下响应，说明工作站与 UR7e 网络连接正常：

```text
64 bytes from 192.168.56.101: icmp_seq=1 ttl=64 time=0.2 ms
```

按 `Ctrl+C` 停止测试。

---

## 3. 启动 UR ROS 2 Driver

打开工作站终端 1，执行：

```bash
source /opt/ros/humble/setup.bash

ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur7e \
  robot_ip:=192.168.56.101 \
  launch_rviz:=true
```

运行后会启动：

* UR ROS 2 Driver；
* `ros2_control` 控制器；
* 机器人状态发布节点；
* RViz 可视化界面。

该终端必须保持运行，不要关闭，也不要按 `Ctrl+C`。

### RViz 姿态检查

驱动正常连接后，RViz 中显示的机械臂关节姿态应与真实 UR7e 的当前姿态一致。

如果 RViz 中显示的是默认零位姿，或者与真实机械臂姿态明显不一致，应检查：

* ROS 2 Driver 是否成功连接机器人；
* `/joint_states` 是否正常发布；
* `joint_state_broadcaster` 是否处于 `active` 状态；
* 是否加载了正确的机器人标定参数；
* `use_mock_hardware` 是否错误地设置为 `true`。

---

## 4. 检查关节状态

新开工作站终端 2，执行：

```bash
source /opt/ros/humble/setup.bash

ros2 topic echo /joint_states --once
```

正常情况下，终端会输出 UR7e 六个关节的状态信息，例如：

```yaml
name:
- shoulder_pan_joint
- shoulder_lift_joint
- elbow_joint
- wrist_1_joint
- wrist_2_joint
- wrist_3_joint

position:
- 0.12
- -1.35
- 1.42
- -1.63
- -1.57
- 0.24
```

其中：

* `position`：关节角，单位为弧度；
* `velocity`：关节速度，单位为弧度每秒；
* `effort`：关节相关的力矩或电流状态。

如果命令一直等待且没有输出，说明当前没有收到 `/joint_states` 消息，需要检查 Driver 是否仍在运行。

还可以检查控制器状态：

```bash
ros2 control list_controllers
```

应至少看到：

```text
joint_state_broadcaster                 active
scaled_joint_trajectory_controller     active
io_and_status_controller               active
```

---

## 5. 确认 MoveIt 配置包

在终端 2 中执行：

```bash
source /opt/ros/humble/setup.bash

ros2 pkg prefix ur_moveit_config
```

正常情况下应输出：

```text
/opt/ros/humble
```

这说明 `ur_moveit_config` 已经正确安装。

如果提示找不到该软件包，需要安装 UR ROS 2 相关软件包：

```bash
sudo apt update
sudo apt install ros-humble-ur
```

---

## 6. 在 UR7e 示教器上启动 External Control 程序

在示教器上执行以下操作：

1. 开启 UR7e 电源；
2. 点击“解除刹车”；
3. 确认机器人状态为正常运行状态；
4. 点击示教器顶部的“程序”；
5. 在机器人程序列表中找到包含 External Control 节点的程序，例如：

```text
control_by_...
```

6. 选中该程序；
7. 选中程序树中的 External Control 节点；
8. 点击右下角的播放按钮；
9. 选择“从选择处播放”。

External Control 程序运行后，机器人会与工作站上的 ROS 2 Driver 建立控制连接。

Driver 终端中通常会出现类似信息：

```text
Robot connected to reverse interface.
Ready to receive control commands.
```

只有建立该连接后，MoveIt 规划得到的轨迹才能发送到真实机器人。

---

## 7. 启动 MoveIt

保持终端 1 中的 UR ROS 2 Driver 持续运行。

在终端 2 中执行：

```bash
source /opt/ros/humble/setup.bash

ros2 launch ur_moveit_config ur_moveit.launch.py \
  ur_type:=ur7e \
  launch_rviz:=true
```

运行后会弹出一个新的 RViz 窗口。

该 RViz 窗口用于：

* 设置目标位姿；
* 进行运动规划；
* 预览规划轨迹；
* 将轨迹发送给真实 UR7e。

---

## 8. 使用 MoveIt 控制 UR7e

在 MoveIt RViz 左侧找到：

```text
MotionPlanning
```

展开：

```text
MotionPlanning
└── Planning
```

将：

```text
Planning Group
```

设置为：

```text
ur_manipulator
```

然后使用 RViz 中机械臂末端的交互标记，轻微拖动末端目标位姿。

测试阶段不要进行大幅度调整，应优先使用较小的位移和姿态变化。

### 规划轨迹

点击：

```text
Plan
```

MoveIt 会生成规划轨迹，并在 RViz 中显示轨迹预览。

需要检查：

* 轨迹是否存在异常绕行；
* 是否可能与工作台或周围设备发生碰撞；
* 目标姿态是否位于机械臂可达范围内；
* 关节是否接近极限位置；
* 规划起点是否与真实机器人当前姿态一致。

### 执行轨迹

确认规划结果安全后，点击：

```text
Execute
```

MoveIt 会将轨迹发送至：

```text
scaled_joint_trajectory_controller
```

随后 UR7e 将按照规划轨迹运动。

也可以使用：

```text
Plan & Execute
```

直接完成规划和执行，但首次测试建议将 `Plan` 和 `Execute` 分开操作。

---

## 9. 推荐启动顺序

完整启动顺序如下：

```text
1. 检查工作站与 UR7e 的网络连接
2. 启动 ur_robot_driver
3. 检查 /joint_states 是否正常
4. UR7e 上电并解除刹车
5. 在示教器中运行 External Control 程序
6. 确认 Driver 已连接 reverse interface
7. 启动 ur_moveit_config
8. 在 RViz 中设置较小的目标位姿
9. 点击 Plan 预览轨迹
10. 确认安全后点击 Execute
```

---

## 10. 常见问题

### 10.1 `/joint_states` 一直没有输出

如果执行：

```bash
ros2 topic echo /joint_states --once
```

后终端一直等待，应检查：

```bash
ros2 node list
ros2 control list_controllers
ros2 topic info /joint_states -v
```

确认：

* `/controller_manager` 存在；
* `joint_state_broadcaster` 为 `active`；
* `/joint_states` 的发布者数量不为零；
* 启动 Driver 的终端仍在运行。

---

### 10.2 MoveIt 提示 Goal was rejected by server

典型错误如下：

```text
Goal was rejected by server
Failed to send trajectory to controller
Solution found but controller failed during execution
```

这通常表示规划已经成功，但机器人端没有准备好执行轨迹。

重点检查：

* UR7e 是否已经上电；
* 是否已经解除刹车；
* External Control 程序是否正在运行；
* Driver 是否出现：

```text
Ready to receive control commands
```

* `scaled_joint_trajectory_controller` 是否处于 `active` 状态。

---

### 10.3 RViz 姿态与真实机器人不一致

先检查：

```bash
ros2 topic echo /joint_states --once
```

如果六个关节角能够正常读取，但机器人模型的连杆几何或末端位置仍有偏差，需要提取该 UR7e 的工厂标定参数：

```bash
ros2 launch ur_calibration calibration_correction.launch.py \
  robot_ip:=192.168.56.101 \
  target_filename:="${HOME}/ur7e_calibration.yaml"
```

然后使用标定文件重新启动 Driver：

```bash
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur7e \
  robot_ip:=192.168.56.101 \
  kinematics_params_file:="${HOME}/ur7e_calibration.yaml" \
  launch_rviz:=true
```

---

## 11. 安全注意事项

首次测试时应遵守以下要求：

* 确保机械臂运动范围内无人；
* 保持示教器急停按钮可立即触及；
* 将速度滑块调低；
* 首次运动只设置较小的位移；
* 必须先点击 `Plan` 查看轨迹；
* 确认轨迹安全后再点击 `Execute`；
* 不要在未运行 External Control 程序时反复发送轨迹；
* 不要同时运行多个可能向机械臂发送控制指令的程序；
* 确认负载质量、负载质心和 TCP 参数设置正确。

---

## 12. 参考资料

UR7e 机械臂工作站远程操控记录：

```text
https://aplas-plus.github.io/Technology/UR7e%E6%9C%BA%E6%A2%B0%E8%87%82%E5%B7%A5%E4%BD%9C%E7%AB%99%E8%BF%9C%E7%A8%8B%E6%93%8D%E6%8E%A7%E8%AE%B0%E5%BD%95/
```

