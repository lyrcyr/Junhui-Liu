#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import itertools
import json
import random
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np


MODULE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = MODULE_ROOT.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

import torch

from robot_goal_diffusion_module3.src.datasets.robot_goal_dataset import (
    RobotGoalDatasetAdapter,
    load_goal_definition,
)
from robot_goal_diffusion_module3.src.models.build import build_model
from robot_goal_diffusion_module3.src.utils.checkpoint import load_checkpoint
from robot_goal_diffusion_module3.src.utils.config import load_yaml, resolve_path
from robot_goal_diffusion_module3.src.utils.normalization import (
    denormalize_action,
    from_serializable_stats,
)


DEFAULT_SCRIPT = MODULE_ROOT / "scripts" / "ur7e_goal_diffusion_infer.script"
POSE_NAMES = ["tcp_x_m", "tcp_y_m", "tcp_z_m", "tcp_rx_rad", "tcp_ry_rad", "tcp_rz_rad"]


def parse_robot_line(line):
    parts = [item.strip() for item in line.split(",")]
    if not parts:
        raise ValueError("empty line")
    if parts[0] == "ERROR":
        return "error", parts[1:]
    if parts[0] == "STATUS":
        return "status", parts[1:]
    if parts[0] not in ("DATA", "INIT"):
        raise ValueError(f"unknown message type: {parts[0]}")

    values = [float(value) for value in parts[1:]]
    if parts[0] == "INIT":
        if len(values) != 24:
            raise ValueError(f"expected 24 INIT values, got {len(values)}")
        return "init", (values[:6], values[6:12], values[12:18], values[18:24])

    if len(values) != 27:
        raise ValueError(f"expected 27 DATA values, got {len(values)}")
    return "data", (
        values[:6],
        values[6:12],
        values[12:18],
        values[18:24],
        values[24:27],
    )


def choose_device(requested):
    if requested is None:
        requested = "cuda"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Use CPU instead.", flush=True)
        requested = "cpu"
    return torch.device(requested)


def resolve_checkpoint(path):
    if path is not None:
        return Path(path).expanduser().resolve()
    for candidate in [
        MODULE_ROOT / "outputs" / "checkpoints" / "best.pt",
        MODULE_ROOT / "outputs" / "checkpoints" / "last.pt",
    ]:
        if candidate.exists():
            return candidate.resolve()
    checkpoints = sorted((MODULE_ROOT / "outputs" / "checkpoints").glob("epoch_*.pt"))
    if checkpoints:
        return checkpoints[-1].resolve()
    raise FileNotFoundError("No checkpoint found under robot_goal_diffusion_module3/outputs/checkpoints")


def load_policy(config_path, checkpoint_path, device):
    cfg = load_yaml(config_path)
    model = build_model(cfg).to(device)
    checkpoint = load_checkpoint(str(checkpoint_path), model, optimizer=None, device=device)
    normalization = from_serializable_stats(checkpoint["normalization"])
    model.eval()
    return cfg, model, normalization, checkpoint


def load_candidate_goals(cfg):
    goal_file = resolve_path(cfg["data"]["goal_file"])
    goals_by_source = load_goal_definition(str(goal_file))
    goals = []
    for source_dir, item in sorted(goals_by_source.items()):
        goals.append(
            {
                "source_dir": source_dir,
                "goal_id": str(item["goal_id"]),
                "position": np.asarray(item["position"], dtype=np.float32),
            }
        )
    if not goals:
        raise RuntimeError(f"No goals found in {goal_file}")
    return goals


def sample_goal(args, cfg, current_tcp):
    rng = random.Random(args.seed)
    if args.goal_mode == "definition":
        goals = load_candidate_goals(cfg)
        goal = rng.choice(goals)
        return goal["position"], {
            "mode": "definition",
            "goal_id": goal["goal_id"],
            "source_dir": goal["source_dir"],
        }

    low = np.asarray(args.goal_box_low, dtype=np.float32)
    high = np.asarray(args.goal_box_high, dtype=np.float32)
    if np.any(high <= low):
        raise ValueError("--goal-box-high must be greater than --goal-box-low on every axis")
    position = np.asarray([rng.uniform(float(lo), float(hi)) for lo, hi in zip(low, high)], dtype=np.float32)
    return position, {"mode": "box"}


def normalize_condition(positions, goal_position, normalization):
    positions = np.asarray(positions, dtype=np.float32)
    goal_position = np.asarray(goal_position, dtype=np.float32)
    hist_positions = positions[1:]
    prev_positions = positions[:-1]
    robot_delta = hist_positions - prev_positions
    goal_relative = goal_position[None, :] - hist_positions

    eps = float(normalization.get("eps", 1.0e-8))
    robot_delta_std = np.asarray(normalization["robot_delta_std"], dtype=np.float32) + eps
    goal_relative_std = np.asarray(normalization["goal_relative_std"], dtype=np.float32) + eps
    condition = np.concatenate(
        [robot_delta / robot_delta_std, goal_relative / goal_relative_std],
        axis=-1,
    )
    return condition.astype(np.float32), robot_delta, goal_relative


def sample_demo_history(args, cfg, current_tcp):
    demo_window, meta = sample_demo_window(args, cfg)
    anchored_window = demo_window - demo_window[-1][None, :] + np.asarray(current_tcp, dtype=np.float32)[None, :]
    return anchored_window.astype(np.float32), meta


def sample_demo_window(args, cfg):
    adapter = RobotGoalDatasetAdapter(cfg)
    demos = adapter.load_demonstrations(args.history_split)
    if not demos:
        raise RuntimeError(f"No demos available for split {args.history_split}")

    rng = random.Random(args.seed)
    demo_index = args.history_demo_index
    if demo_index is None:
        demo_index = rng.randrange(len(demos))
    demo = demos[int(demo_index) % len(demos)]

    hist_len = int(cfg["data"]["hist_len"])
    min_index = hist_len
    max_index = len(demo.tcp) - 1
    if max_index < min_index:
        raise RuntimeError(f"Demo {demo.demo_id} is too short for hist_len={hist_len}")

    if args.history_current_index is None:
        current_index = rng.randint(min_index, max_index)
    else:
        current_index = max(min_index, min(int(args.history_current_index), max_index))

    demo_window = np.asarray(
        demo.tcp[current_index - hist_len : current_index + 1],
        dtype=np.float32,
    )
    demo_speed = trajectory_speed_stats(demo_window, float(args.sample_period_ms) / 1000.0)
    meta = {
        "mode": "demo",
        "split": args.history_split,
        "demo_index": int(demo_index),
        "demo_id": str(demo.demo_id),
        "current_index": int(current_index),
        "source_goal_id": str(demo.goal_id),
        "source_initial_xyz_m": np.asarray(demo.tcp[0], dtype=float).tolist(),
        "source_goal_xyz_m": np.asarray(demo.goal_position, dtype=float).tolist(),
        "history_speed_mean_m_s": demo_speed["mean_m_s"],
        "history_speed_max_m_s": demo_speed["max_m_s"],
    }
    return demo_window, meta


def save_data_initial_json(path, history_meta, cfg):
    source_initial = np.asarray(history_meta["source_initial_xyz_m"], dtype=float)
    payload = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "description": "Module 3 real-robot data initial TCP read from goal_inference_module2/data/raw_admittance.",
        "source_demo": history_meta["demo_id"],
        "source_split": history_meta["split"],
        "source_goal_id": history_meta["source_goal_id"],
        "source_current_index": history_meta["current_index"],
        "sample_rate_hz": float(cfg["data"].get("sample_rate", 100.0)),
        "tcp_xyz_m": {
            "x": float(source_initial[0]),
            "y": float(source_initial[1]),
            "z": float(source_initial[2]),
        },
        "tcp_xyz_list_m": source_initial.tolist(),
    }
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return Path(path)


@torch.no_grad()
def predict_once(model, condition_input, cfg, normalization, device):
    condition_tensor = torch.as_tensor(condition_input[None, ...], dtype=torch.float32, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    global_cond = model.condition_encoder(condition_tensor)
    pred_norm = model.diffusion.ddim_sample(
        global_cond,
        horizon=int(cfg["data"]["pred_len"]),
        traj_dim=int(cfg["data"]["traj_dim"]),
        steps=int(cfg["inference"].get("ddim_steps", 1)),
        eta=float(cfg["inference"].get("eta", 0.0)),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    pred_delta = denormalize_action(pred_norm[0], normalization).detach().cpu().numpy()
    return pred_delta.astype(np.float32), elapsed_ms


def render_script(script_path, callback_ip, listen_port):
    script = Path(script_path).read_text(encoding="utf-8")
    script = script.replace('server_ip = "192.168.56.10"', f'server_ip = "{callback_ip}"')
    script = script.replace("server_port = 50004", f"server_port = {int(listen_port)}")
    if not script.endswith("\n"):
        script += "\n"
    return script.encode("utf-8")


def send_urscript(robot_ip, robot_port, script_path, callback_ip, listen_port):
    script = render_script(script_path, callback_ip, listen_port)
    with socket.create_connection((robot_ip, robot_port), timeout=5.0) as sock:
        sock.sendall(script)
        sock.shutdown(socket.SHUT_WR)
        time.sleep(0.2)


def delayed_send(args):
    time.sleep(args.send_delay)
    print(
        f"Sending {args.script} to UR7e at {args.robot_ip}:{args.robot_port} "
        f"(callback {args.callback_ip}:{args.listen_port}) ...",
        flush=True,
    )
    send_urscript(
        args.robot_ip,
        args.robot_port,
        args.script,
        args.callback_ip,
        args.listen_port,
    )
    print("URScript sent. Waiting for UR7e to connect back...", flush=True)


def send_stop_command(conn):
    try:
        conn.sendall(b"(8888.0,0.0,0.0)\n")
    except OSError:
        pass


def save_outputs(
    log_dir,
    initial_tcp,
    goal_position,
    goal_meta,
    history_positions,
    pred_delta,
    elapsed_ms,
    args,
    history_meta,
):
    log_dir.mkdir(parents=True, exist_ok=True)
    current_tcp = np.asarray(history_positions[-1], dtype=np.float32)
    pred_abs = current_tcp[None, :] + np.cumsum(pred_delta, axis=0)

    prediction_path = log_dir / "random_goal_prediction.csv"
    history_path = log_dir / "condition_history.csv"
    with history_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["history_index", "tcp_x_m", "tcp_y_m", "tcp_z_m"])
        for index, xyz in enumerate(np.asarray(history_positions, dtype=np.float32)):
            writer.writerow(
                [
                    index - (len(history_positions) - 1),
                    f"{xyz[0]:.9f}",
                    f"{xyz[1]:.9f}",
                    f"{xyz[2]:.9f}",
                ]
            )

    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "future_index",
                "future_time_ms",
                "pred_x_m",
                "pred_y_m",
                "pred_z_m",
                "delta_x_m",
                "delta_y_m",
                "delta_z_m",
            ]
        )
        sample_period_ms = float(args.sample_period_ms)
        for index, (abs_xyz, delta_xyz) in enumerate(zip(pred_abs, pred_delta)):
            writer.writerow(
                [
                    index,
                    (index + 1) * sample_period_ms,
                    f"{abs_xyz[0]:.9f}",
                    f"{abs_xyz[1]:.9f}",
                    f"{abs_xyz[2]:.9f}",
                    f"{delta_xyz[0]:.9f}",
                    f"{delta_xyz[1]:.9f}",
                    f"{delta_xyz[2]:.9f}",
                ]
            )

    summary = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(args.checkpoint_resolved),
        "config": str(args.config),
        "device": str(args.device_resolved),
        "ddim_steps": int(args.ddim_steps_effective),
        "inference_elapsed_ms": float(elapsed_ms),
        "initial_tcp_xyz_m": np.asarray(initial_tcp, dtype=float).tolist(),
        "current_tcp_xyz_m": current_tcp.astype(float).tolist(),
        "goal_xyz_m": np.asarray(goal_position, dtype=float).tolist(),
        "goal_meta": goal_meta,
        "goal_distance_m": float(np.linalg.norm(goal_position - current_tcp)),
        "history_meta": history_meta,
        "history_count": int(len(history_positions) - 1),
        "history_csv": str(history_path),
        "prediction_count": int(len(pred_delta)),
        "prediction_csv": str(prediction_path),
    }
    summary_path = log_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    return prediction_path, summary_path, pred_abs


def trajectory_speed_stats(points, dt_s):
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 2:
        return {"mean_m_s": 0.0, "max_m_s": 0.0}
    speeds = np.linalg.norm(np.diff(points, axis=0), axis=1) / float(dt_s)
    return {
        "mean_m_s": float(np.mean(speeds)),
        "max_m_s": float(np.max(speeds)),
    }


def update_summary(summary_path, execution_summary):
    with Path(summary_path).open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    summary["execution"] = execution_summary
    with Path(summary_path).open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")


def drain_robot_messages(conn, buffer, deadline_s):
    conn.setblocking(False)
    try:
        while time.monotonic() < deadline_s:
            try:
                chunk = conn.recv(4096)
            except BlockingIOError:
                time.sleep(0.001)
                continue
            except ConnectionResetError:
                return buffer, True
            if not chunk:
                return buffer, True
            buffer += chunk
            while b"\n" in buffer:
                raw_line, buffer = buffer.split(b"\n", 1)
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                message_type, payload = parse_robot_line(line)
                if message_type == "status":
                    print(f"UR7e STATUS: {','.join(payload)}", flush=True)
                elif message_type == "error":
                    print(f"UR7e ERROR: {','.join(payload)}", flush=True)
                    return buffer, False
        return buffer, True
    finally:
        conn.setblocking(True)


def execute_prediction(conn, buffer, initial_tcp, current_tcp, pred_abs, log_dir, args):
    initial_tcp = np.asarray(initial_tcp, dtype=np.float32)
    current_tcp = np.asarray(current_tcp, dtype=np.float32)
    pred_abs = np.asarray(pred_abs, dtype=np.float32)
    model_dt_s = float(args.sample_period_ms) / 1000.0
    command_dt_s = 1.0 / float(args.execute_rate_hz)
    substeps = max(1, int(round(model_dt_s / command_dt_s)))
    command_dt_s = model_dt_s / float(substeps)

    waypoints = np.vstack([current_tcp[None, :], pred_abs])
    model_speed = trajectory_speed_stats(waypoints, model_dt_s)
    waypoint_displacements = np.linalg.norm(waypoints - initial_tcp[None, :], axis=1)
    max_waypoint_displacement = float(np.max(waypoint_displacements))
    if model_speed["max_m_s"] > float(args.max_execute_speed) and not args.ignore_speed_check:
        raise RuntimeError(
            "Predicted trajectory is too fast for this test: "
            f"{model_speed['max_m_s']:.4f} m/s > {args.max_execute_speed:.4f} m/s. "
            "Use --max-execute-speed or --ignore-speed-check if you really intend to run it."
        )
    if max_waypoint_displacement > float(args.max_execute_displacement):
        raise RuntimeError(
            "Predicted trajectory displacement is too large: "
            f"{max_waypoint_displacement:.4f} m > {args.max_execute_displacement:.4f} m"
        )

    previous_target = current_tcp.copy()
    max_command_speed = 0.0
    max_displacement = 0.0
    command_index = 0
    start_time = time.perf_counter()

    command_path = log_dir / "executed_command_stream.csv"
    with command_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "command_index",
                "elapsed_s",
                "model_segment",
                "alpha",
                "target_x_m",
                "target_y_m",
                "target_z_m",
                "command_dx_m",
                "command_dy_m",
                "command_dz_m",
                "command_speed_m_s",
                "command_displacement_m",
            ]
        )

        print(
            f"Executing prediction: {len(pred_abs)} model points, "
            f"{substeps} host commands/model point, command dt {command_dt_s * 1000.0:.2f} ms",
            flush=True,
        )
        print(
            "Predicted waypoint speed: "
            f"mean={model_speed['mean_m_s']:.4f} m/s, max={model_speed['max_m_s']:.4f} m/s",
            flush=True,
        )

        for segment_index in range(1, len(waypoints)):
            segment_start = waypoints[segment_index - 1]
            segment_end = waypoints[segment_index]
            for step in range(1, substeps + 1):
                alpha = float(step) / float(substeps)
                target = segment_start * (1.0 - alpha) + segment_end * alpha
                command_delta = target - initial_tcp
                command_speed = float(np.linalg.norm(target - previous_target) / command_dt_s)
                displacement = float(np.linalg.norm(command_delta))
                max_command_speed = max(max_command_speed, command_speed)
                max_displacement = max(max_displacement, displacement)
                if command_speed > float(args.max_execute_speed) and not args.ignore_speed_check:
                    raise RuntimeError(
                        "Predicted command is too fast for this test: "
                        f"{command_speed:.4f} m/s > {args.max_execute_speed:.4f} m/s. "
                        "Use --max-execute-speed or --ignore-speed-check if you really intend to run it."
                    )
                if displacement > float(args.max_execute_displacement):
                    raise RuntimeError(
                        "Predicted command displacement is too large: "
                        f"{displacement:.4f} m > {args.max_execute_displacement:.4f} m"
                    )

                next_time = start_time + command_index * command_dt_s
                sleep_s = next_time - time.perf_counter()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

                conn.sendall(
                    f"({command_delta[0]:.9f},{command_delta[1]:.9f},{command_delta[2]:.9f})\n".encode(
                        "ascii"
                    )
                )
                elapsed_s = time.perf_counter() - start_time
                writer.writerow(
                    [
                        command_index,
                        f"{elapsed_s:.9f}",
                        segment_index - 1,
                        f"{alpha:.6f}",
                        f"{target[0]:.9f}",
                        f"{target[1]:.9f}",
                        f"{target[2]:.9f}",
                        f"{command_delta[0]:.9f}",
                        f"{command_delta[1]:.9f}",
                        f"{command_delta[2]:.9f}",
                        f"{command_speed:.9f}",
                        f"{displacement:.9f}",
                    ]
                )
                previous_target = target
                command_index += 1
                if command_index % 40 == 0:
                    buffer, ok = drain_robot_messages(conn, buffer, time.monotonic() + 0.001)
                    if not ok:
                        raise RuntimeError("UR7e reported an error or disconnected during execution")

    actual_duration_s = time.perf_counter() - start_time
    stop_target_delta = pred_abs[-1] - initial_tcp
    for _ in range(max(4, substeps)):
        conn.sendall(
            f"({stop_target_delta[0]:.9f},{stop_target_delta[1]:.9f},{stop_target_delta[2]:.9f})\n".encode(
                "ascii"
            )
        )
        time.sleep(command_dt_s)

    summary = {
        "enabled": True,
        "command_csv": str(command_path),
        "execute_rate_hz": float(args.execute_rate_hz),
        "command_dt_s": float(command_dt_s),
        "host_commands": int(command_index),
        "planned_duration_s": float((command_index - 1) * command_dt_s if command_index else 0.0),
        "actual_send_duration_s": float(actual_duration_s),
        "model_speed_mean_m_s": model_speed["mean_m_s"],
        "model_speed_max_m_s": model_speed["max_m_s"],
        "command_speed_max_m_s": float(max_command_speed),
        "command_displacement_max_m": float(max_displacement),
    }
    print(
        "Execution sent: "
        f"{command_index} commands in {actual_duration_s:.3f}s, "
        f"max command speed {max_command_speed:.4f} m/s",
        flush=True,
    )
    return buffer, summary


def append_continuous_prediction(path, plan_id, current_tcp, pred_abs, pred_delta, elapsed_ms, sample_period_ms):
    new_file = not Path(path).exists()
    with Path(path).open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(
                [
                    "plan_id",
                    "future_index",
                    "future_time_ms",
                    "anchor_x_m",
                    "anchor_y_m",
                    "anchor_z_m",
                    "pred_x_m",
                    "pred_y_m",
                    "pred_z_m",
                    "delta_x_m",
                    "delta_y_m",
                    "delta_z_m",
                    "inference_elapsed_ms",
                ]
            )
        for index, (abs_xyz, delta_xyz) in enumerate(zip(pred_abs, pred_delta)):
            writer.writerow(
                [
                    plan_id,
                    index,
                    (index + 1) * float(sample_period_ms),
                    f"{current_tcp[0]:.9f}",
                    f"{current_tcp[1]:.9f}",
                    f"{current_tcp[2]:.9f}",
                    f"{abs_xyz[0]:.9f}",
                    f"{abs_xyz[1]:.9f}",
                    f"{abs_xyz[2]:.9f}",
                    f"{delta_xyz[0]:.9f}",
                    f"{delta_xyz[1]:.9f}",
                    f"{delta_xyz[2]:.9f}",
                    f"{elapsed_ms:.6f}",
                ]
            )


def init_continuous_command_log(path):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "command_index",
                "plan_id",
                "elapsed_s",
                "model_segment",
                "alpha",
                "target_x_m",
                "target_y_m",
                "target_z_m",
                "command_dx_m",
                "command_dy_m",
                "command_dz_m",
                "command_speed_m_s",
                "command_displacement_m",
            ]
        )


def move_to_data_initial(conn, buffer, initial_tcp, current_tcp, target_tcp, log_dir, args, label="return"):
    initial_tcp = np.asarray(initial_tcp, dtype=np.float32)
    current_tcp = np.asarray(current_tcp, dtype=np.float32)
    target_tcp = np.asarray(target_tcp, dtype=np.float32)
    distance = float(np.linalg.norm(target_tcp - current_tcp))
    if distance <= float(args.return_tolerance):
        print(
            f"Already near data initial position: distance={distance:.4f} m",
            flush=True,
        )
        return buffer, target_tcp, {"enabled": True, "skipped": True, "distance_m": distance}

    displacement = float(np.linalg.norm(target_tcp - initial_tcp))
    if displacement > float(args.max_execute_displacement):
        raise RuntimeError(
            "Data initial target is too far from URScript initial TCP: "
            f"{displacement:.4f} m > {args.max_execute_displacement:.4f} m"
        )

    command_dt_s = 1.0 / float(args.execute_rate_hz)
    speed = max(1.0e-6, float(args.return_speed))
    steps = max(1, int(np.ceil(distance / speed / command_dt_s)))
    actual_speed = distance / (steps * command_dt_s)
    safe_label = str(label).replace("/", "_").replace("\\", "_")
    path = log_dir / f"{safe_label}_to_data_initial_command_stream.csv"
    print(
        "Returning to data initial TCP: "
        f"target=({target_tcp[0]:.6f}, {target_tcp[1]:.6f}, {target_tcp[2]:.6f}) m, "
        f"distance={distance:.4f} m, speed={actual_speed:.4f} m/s, commands={steps}",
        flush=True,
    )

    start_time = time.perf_counter()
    previous_target = current_tcp.copy()
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "command_index",
                "elapsed_s",
                "target_x_m",
                "target_y_m",
                "target_z_m",
                "command_dx_m",
                "command_dy_m",
                "command_dz_m",
                "command_speed_m_s",
            ]
        )
        for index in range(steps):
            alpha = float(index + 1) / float(steps)
            target = current_tcp * (1.0 - alpha) + target_tcp * alpha
            command_delta = target - initial_tcp
            command_speed = float(np.linalg.norm(target - previous_target) / command_dt_s)
            next_time = start_time + index * command_dt_s
            sleep_s = next_time - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            conn.sendall(
                f"({command_delta[0]:.9f},{command_delta[1]:.9f},{command_delta[2]:.9f})\n".encode(
                    "ascii"
                )
            )
            writer.writerow(
                [
                    index,
                    f"{time.perf_counter() - start_time:.9f}",
                    f"{target[0]:.9f}",
                    f"{target[1]:.9f}",
                    f"{target[2]:.9f}",
                    f"{command_delta[0]:.9f}",
                    f"{command_delta[1]:.9f}",
                    f"{command_delta[2]:.9f}",
                    f"{command_speed:.9f}",
                ]
            )
            previous_target = target
            if index % 40 == 0:
                buffer, ok = drain_robot_messages(conn, buffer, time.monotonic() + 0.001)
                if not ok:
                    raise RuntimeError("UR7e reported an error or disconnected while returning to data initial")

    hold_delta = target_tcp - initial_tcp
    for _ in range(max(4, int(round(float(args.execute_rate_hz) * 0.05)))):
        conn.sendall(
            f"({hold_delta[0]:.9f},{hold_delta[1]:.9f},{hold_delta[2]:.9f})\n".encode(
                "ascii"
            )
        )
        time.sleep(command_dt_s)
    return buffer, target_tcp, {
        "enabled": True,
        "skipped": False,
        "command_csv": str(path),
        "distance_m": distance,
        "speed_m_s": actual_speed,
        "commands": int(steps),
    }


def execute_prediction_chunk(
    conn,
    buffer,
    initial_tcp,
    current_tcp,
    pred_abs,
    command_path,
    args,
    plan_id,
    command_index,
    global_start_time,
):
    initial_tcp = np.asarray(initial_tcp, dtype=np.float32)
    current_tcp = np.asarray(current_tcp, dtype=np.float32)
    pred_abs = np.asarray(pred_abs, dtype=np.float32)
    model_dt_s = float(args.sample_period_ms) / 1000.0
    command_dt_s_nominal = 1.0 / float(args.execute_rate_hz)
    substeps = max(1, int(round(model_dt_s / command_dt_s_nominal)))
    command_dt_s = model_dt_s / float(substeps)
    chunk_points = max(1, min(int(args.execute_model_points), len(pred_abs)))
    waypoints = np.vstack([current_tcp[None, :], pred_abs[:chunk_points]])
    model_speed = trajectory_speed_stats(waypoints, model_dt_s)
    waypoint_displacements = np.linalg.norm(waypoints - initial_tcp[None, :], axis=1)
    max_waypoint_displacement = float(np.max(waypoint_displacements))
    if model_speed["max_m_s"] > float(args.max_execute_speed) and not args.ignore_speed_check:
        raise RuntimeError(
            "Predicted trajectory chunk is too fast: "
            f"{model_speed['max_m_s']:.4f} m/s > {args.max_execute_speed:.4f} m/s"
        )
    if max_waypoint_displacement > float(args.max_execute_displacement):
        raise RuntimeError(
            "Predicted trajectory chunk displacement is too large: "
            f"{max_waypoint_displacement:.4f} m > {args.max_execute_displacement:.4f} m"
        )

    previous_target = current_tcp.copy()
    max_command_speed = 0.0
    max_displacement = 0.0
    executed_model_targets = []
    print(
        f"Plan {plan_id}: execute first {chunk_points}/{len(pred_abs)} model points, "
        f"pred speed mean={model_speed['mean_m_s']:.4f} m/s max={model_speed['max_m_s']:.4f} m/s",
        flush=True,
    )

    with Path(command_path).open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for segment_index in range(1, len(waypoints)):
            segment_start = waypoints[segment_index - 1]
            segment_end = waypoints[segment_index]
            for step in range(1, substeps + 1):
                alpha = float(step) / float(substeps)
                target = segment_start * (1.0 - alpha) + segment_end * alpha
                command_delta = target - initial_tcp
                command_speed = float(np.linalg.norm(target - previous_target) / command_dt_s)
                displacement = float(np.linalg.norm(command_delta))
                max_command_speed = max(max_command_speed, command_speed)
                max_displacement = max(max_displacement, displacement)
                if command_speed > float(args.max_execute_speed) and not args.ignore_speed_check:
                    raise RuntimeError(
                        "Predicted command is too fast: "
                        f"{command_speed:.4f} m/s > {args.max_execute_speed:.4f} m/s"
                    )
                if displacement > float(args.max_execute_displacement):
                    raise RuntimeError(
                        "Predicted command displacement is too large: "
                        f"{displacement:.4f} m > {args.max_execute_displacement:.4f} m"
                    )

                next_time = global_start_time + command_index * command_dt_s
                sleep_s = next_time - time.perf_counter()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

                conn.sendall(
                    f"({command_delta[0]:.9f},{command_delta[1]:.9f},{command_delta[2]:.9f})\n".encode(
                        "ascii"
                    )
                )
                elapsed_s = time.perf_counter() - global_start_time
                writer.writerow(
                    [
                        command_index,
                        plan_id,
                        f"{elapsed_s:.9f}",
                        segment_index - 1,
                        f"{alpha:.6f}",
                        f"{target[0]:.9f}",
                        f"{target[1]:.9f}",
                        f"{target[2]:.9f}",
                        f"{command_delta[0]:.9f}",
                        f"{command_delta[1]:.9f}",
                        f"{command_delta[2]:.9f}",
                        f"{command_speed:.9f}",
                        f"{displacement:.9f}",
                    ]
                )
                previous_target = target
                command_index += 1
                if command_index % 40 == 0:
                    buffer, ok = drain_robot_messages(conn, buffer, time.monotonic() + 0.001)
                    if not ok:
                        raise RuntimeError("UR7e reported an error or disconnected during execution")
            executed_model_targets.append(segment_end.copy())

    return buffer, command_index, np.asarray(executed_model_targets, dtype=np.float32), {
        "model_speed_mean_m_s": model_speed["mean_m_s"],
        "model_speed_max_m_s": model_speed["max_m_s"],
        "command_speed_max_m_s": float(max_command_speed),
        "command_displacement_max_m": float(max_displacement),
        "executed_model_points": int(chunk_points),
        "substeps": int(substeps),
    }


def run(args):
    device = choose_device(args.device)
    checkpoint_path = resolve_checkpoint(args.checkpoint)
    args.checkpoint_resolved = checkpoint_path
    args.device_resolved = device

    cfg, model, normalization, checkpoint = load_policy(args.config, checkpoint_path, device)
    if args.ddim_steps is not None:
        cfg["inference"]["ddim_steps"] = int(args.ddim_steps)
    args.ddim_steps_effective = int(cfg["inference"].get("ddim_steps", 1))
    preloaded_demo_window = None
    preloaded_history_meta = None
    if args.history_mode == "demo":
        preloaded_demo_window, preloaded_history_meta = sample_demo_window(args, cfg)
        data_initial_json_path = Path(args.data_initial_json)
        save_data_initial_json(data_initial_json_path, preloaded_history_meta, cfg)
        print(f"Saved data initial TCP JSON to {data_initial_json_path}", flush=True)

    hist_len = int(cfg["data"]["hist_len"])
    sample_stride = max(1, int(round(float(args.sample_period_ms) / 2.5)))
    required_raw_samples = hist_len * sample_stride + 1
    target_model_samples = 1 if args.history_mode == "demo" else hist_len + 1

    print(f"Checkpoint: {checkpoint_path}", flush=True)
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}", flush=True)
    print(f"Device: {device}, DDIM steps: {args.ddim_steps_effective}", flush=True)
    print(
        f"History mode: {args.history_mode}. Need {target_model_samples} live model-rate TCP samples "
        f"(up to about {required_raw_samples} raw frames at {args.sample_period_ms:.1f} ms/sample).",
        flush=True,
    )

    session_stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(args.log_dir) / f"ur7e_goal_diffusion_infer_{session_stamp}"
    raw_log_path = log_dir / "tcp_stream.csv"
    log_dir.mkdir(parents=True, exist_ok=True)
    with raw_log_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["raw_index", "model_index", *POSE_NAMES])

    initial_tcp = None
    raw_index = 0
    model_index = 0
    history_positions = deque(maxlen=hist_len + 1)
    servo_ready = False
    buffer = b""
    sender = threading.Thread(target=delayed_send, args=(args,), daemon=True)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.listen_host, args.listen_port))
        server.listen(1)
        server.settimeout(args.accept_timeout)
        print(f"Listening on {args.listen_host}:{args.listen_port}", flush=True)
        sender.start()

        try:
            conn, peer = server.accept()
        except socket.timeout:
            print("Timed out waiting for UR7e to connect back.", flush=True)
            return 1

        with conn:
            print(f"UR7e connected from {peer[0]}:{peer[1]}", flush=True)
            while len(history_positions) < target_model_samples or (args.execute and not servo_ready):
                chunk = conn.recv(4096)
                if not chunk:
                    print("UR7e disconnected before enough TCP history was collected.", flush=True)
                    return 1
                buffer += chunk
                while b"\n" in buffer:
                    raw_line, buffer = buffer.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    message_type, payload = parse_robot_line(line)
                    if message_type == "status":
                        print(f"UR7e STATUS: {','.join(payload)}", flush=True)
                        if payload and payload[0] == "SERVO_THREAD_STARTED":
                            servo_ready = True
                        continue
                    if message_type == "error":
                        print(f"UR7e ERROR: {','.join(payload)}", flush=True)
                        send_stop_command(conn)
                        return 1
                    if message_type == "init":
                        joint_angles, tcp_pose, _wrench, _offset = payload
                        initial_tcp = np.asarray(tcp_pose[:3], dtype=np.float32)
                        print(
                            "Initial TCP: "
                            f"({initial_tcp[0]:.6f}, {initial_tcp[1]:.6f}, {initial_tcp[2]:.6f}) m",
                            flush=True,
                        )
                        if args.history_mode == "demo" and not history_positions:
                            history_positions.append(initial_tcp.copy())
                            with raw_log_path.open("a", encoding="utf-8", newline="") as handle:
                                writer = csv.writer(handle)
                                writer.writerow(
                                    [
                                        raw_index,
                                        model_index,
                                        *[f"{value:.9f}" for value in tcp_pose],
                                    ]
                                )
                            model_index += 1
                            print(
                                f"Collected {len(history_positions)}/{target_model_samples} TCP samples from INIT",
                                flush=True,
                            )
                        continue

                    _joint_angles, tcp_pose, _wrench, _offset, _control_force = payload
                    raw_index += 1
                    if raw_index % sample_stride != 0:
                        continue
                    tcp_xyz = np.asarray(tcp_pose[:3], dtype=np.float32)
                    history_positions.append(tcp_xyz)
                    with raw_log_path.open("a", encoding="utf-8", newline="") as handle:
                        writer = csv.writer(handle)
                        writer.writerow([raw_index, model_index, *[f"{value:.9f}" for value in tcp_pose]])
                    model_index += 1
                    if model_index % 10 == 0 or len(history_positions) == target_model_samples:
                        print(f"Collected {len(history_positions)}/{target_model_samples} TCP samples", flush=True)
                    if len(history_positions) >= target_model_samples and (not args.execute or servo_ready):
                        break

            live_history_array = np.asarray(history_positions, dtype=np.float32)
            if args.history_mode == "demo":
                current_live_tcp = live_history_array[-1]
                history_meta = dict(preloaded_history_meta)
                return_summary = {"enabled": False}
                if args.execute and args.return_to_data_initial:
                    data_initial_tcp = np.asarray(
                        history_meta["source_initial_xyz_m"],
                        dtype=np.float32,
                    )
                    buffer, current_live_tcp, return_summary = move_to_data_initial(
                        conn,
                        buffer,
                        initial_tcp if initial_tcp is not None else current_live_tcp,
                        current_live_tcp,
                        data_initial_tcp,
                        log_dir,
                        args,
                        label="startup_return",
                    )
                history_array = (
                    preloaded_demo_window
                    - preloaded_demo_window[-1][None, :]
                    + current_live_tcp[None, :]
                ).astype(np.float32)
                history_meta["return_to_data_initial"] = return_summary
                history_meta["anchored_tail_xyz_m"] = np.asarray(current_live_tcp, dtype=float).tolist()
                print(
                    "Loaded demo history: "
                    f"{history_meta['demo_id']} @ index {history_meta['current_index']}, "
                    f"speed mean={history_meta['history_speed_mean_m_s']:.4f} m/s, "
                    f"max={history_meta['history_speed_max_m_s']:.4f} m/s",
                    flush=True,
                )
            else:
                history_array = live_history_array
                history_meta = {
                    "mode": "live",
                    "sample_stride": int(sample_stride),
                    "raw_sample_period_ms": 2.5,
                    "model_sample_period_ms": float(args.sample_period_ms),
                }
            history_deque = deque(history_array, maxlen=hist_len + 1)
            current_tcp = np.asarray(history_deque[-1], dtype=np.float32)
            goal_position, goal_meta = sample_goal(args, cfg, current_tcp)
            print(
                "Random goal: "
                f"({goal_position[0]:.6f}, {goal_position[1]:.6f}, {goal_position[2]:.6f}) m "
                f"distance={np.linalg.norm(goal_position - current_tcp):.4f} m",
                flush=True,
            )

            initial_anchor = initial_tcp if initial_tcp is not None else np.asarray(history_deque[0], dtype=np.float32)
            first_condition_input, _robot_delta, _goal_relative = normalize_condition(
                np.asarray(history_deque, dtype=np.float32),
                goal_position,
                normalization,
            )
            first_pred_delta, first_elapsed_ms = predict_once(
                model,
                first_condition_input,
                cfg,
                normalization,
                device,
            )
            prediction_path, summary_path, first_pred_abs = save_outputs(
                log_dir,
                initial_anchor,
                goal_position,
                goal_meta,
                np.asarray(history_deque, dtype=np.float32),
                first_pred_delta,
                first_elapsed_ms,
                args,
                history_meta,
            )
            print(f"Plan 0 inference time: {first_elapsed_ms:.3f} ms", flush=True)
            print(
                "First prediction point: "
                f"({first_pred_abs[0, 0]:.6f}, {first_pred_abs[0, 1]:.6f}, {first_pred_abs[0, 2]:.6f}) m",
                flush=True,
            )
            print(f"Saved prediction CSV to {prediction_path}", flush=True)
            print(f"Saved summary to {summary_path}", flush=True)
            if args.execute:
                continuous_prediction_path = log_dir / "continuous_predictions.csv"
                continuous_command_path = log_dir / "continuous_command_stream.csv"
                command_index = 0
                global_start_time = time.perf_counter()
                plan_summaries = []
                last_commanded_tcp = np.asarray(history_deque[-1], dtype=np.float32)
                try:
                    init_continuous_command_log(continuous_command_path)
                    shutdown_return_summary = {"enabled": False}

                    plan_iter = (
                        range(int(args.num_inferences))
                        if int(args.num_inferences) > 0
                        else itertools.count()
                    )
                    for plan_id in plan_iter:
                        current_tcp = np.asarray(history_deque[-1], dtype=np.float32)
                        if plan_id == 0:
                            pred_delta = first_pred_delta
                            pred_abs = first_pred_abs
                            elapsed_ms = first_elapsed_ms
                        else:
                            condition_input, _robot_delta, _goal_relative = normalize_condition(
                                np.asarray(history_deque, dtype=np.float32),
                                goal_position,
                                normalization,
                            )
                            pred_delta, elapsed_ms = predict_once(
                                model,
                                condition_input,
                                cfg,
                                normalization,
                                device,
                            )
                            pred_abs = current_tcp[None, :] + np.cumsum(pred_delta, axis=0)
                        append_continuous_prediction(
                            continuous_prediction_path,
                            plan_id,
                            current_tcp,
                            pred_abs,
                            pred_delta,
                            elapsed_ms,
                            args.sample_period_ms,
                        )
                        buffer, command_index, executed_targets, plan_summary = execute_prediction_chunk(
                            conn,
                            buffer,
                            initial_anchor,
                            current_tcp,
                            pred_abs,
                            continuous_command_path,
                            args,
                            plan_id,
                            command_index,
                            global_start_time,
                        )
                        for target in executed_targets:
                            history_deque.append(target)
                        if len(executed_targets) > 0:
                            last_commanded_tcp = np.asarray(executed_targets[-1], dtype=np.float32)
                        goal_distance = float(np.linalg.norm(goal_position - np.asarray(history_deque[-1], dtype=np.float32)))
                        plan_summary.update(
                            {
                                "plan_id": int(plan_id),
                                "inference_elapsed_ms": float(elapsed_ms),
                                "goal_distance_m": goal_distance,
                                "history_tail_xyz_m": np.asarray(history_deque[-1], dtype=float).tolist(),
                            }
                        )
                        plan_summaries.append(plan_summary)
                        print(
                            f"Plan {plan_id}: inference {elapsed_ms:.2f} ms, "
                            f"goal distance {goal_distance:.4f} m, total commands {command_index}",
                            flush=True,
                        )
                        if float(args.goal_tolerance) > 0.0 and goal_distance <= float(args.goal_tolerance):
                            print(f"Goal tolerance reached: {goal_distance:.4f} m", flush=True)
                            break

                    if args.return_on_exit and args.history_mode == "demo":
                        buffer, last_commanded_tcp, shutdown_return_summary = move_to_data_initial(
                            conn,
                            buffer,
                            initial_anchor,
                            last_commanded_tcp,
                            np.asarray(history_meta["source_initial_xyz_m"], dtype=np.float32),
                            log_dir,
                            args,
                            label="shutdown_return",
                        )

                    execution_summary = {
                        "enabled": True,
                        "mode": "continuous",
                        "continuous_prediction_csv": str(continuous_prediction_path),
                        "continuous_command_csv": str(continuous_command_path),
                        "num_inferences": int(len(plan_summaries)),
                        "host_commands": int(command_index),
                        "execute_model_points": int(args.execute_model_points),
                        "execute_rate_hz": float(args.execute_rate_hz),
                        "total_send_duration_s": float(time.perf_counter() - global_start_time),
                        "max_model_speed_m_s": float(max(item["model_speed_max_m_s"] for item in plan_summaries)) if plan_summaries else 0.0,
                        "max_command_speed_m_s": float(max(item["command_speed_max_m_s"] for item in plan_summaries)) if plan_summaries else 0.0,
                        "shutdown_return_to_data_initial": shutdown_return_summary,
                        "plans": plan_summaries,
                    }
                    update_summary(summary_path, execution_summary)
                except KeyboardInterrupt:
                    print("Interrupted by user. Returning to data initial before stop...", flush=True)
                    shutdown_return_summary = {"enabled": False}
                    if args.return_on_exit and args.history_mode == "demo":
                        try:
                            buffer, last_commanded_tcp, shutdown_return_summary = move_to_data_initial(
                                conn,
                                buffer,
                                initial_anchor,
                                last_commanded_tcp,
                                np.asarray(history_meta["source_initial_xyz_m"], dtype=np.float32),
                                log_dir,
                                args,
                                label="shutdown_return",
                            )
                        except Exception as return_exc:
                            shutdown_return_summary = {
                                "enabled": True,
                                "failed": True,
                                "error": str(return_exc),
                            }
                            print(f"Return-to-initial failed: {return_exc}", flush=True)
                    execution_summary = {
                        "enabled": True,
                        "mode": "continuous",
                        "interrupted": True,
                        "continuous_prediction_csv": str(continuous_prediction_path),
                        "continuous_command_csv": str(continuous_command_path),
                        "num_inferences": int(len(plan_summaries)),
                        "host_commands": int(command_index),
                        "execute_model_points": int(args.execute_model_points),
                        "execute_rate_hz": float(args.execute_rate_hz),
                        "total_send_duration_s": float(time.perf_counter() - global_start_time),
                        "max_model_speed_m_s": float(max(item["model_speed_max_m_s"] for item in plan_summaries)) if plan_summaries else 0.0,
                        "max_command_speed_m_s": float(max(item["command_speed_max_m_s"] for item in plan_summaries)) if plan_summaries else 0.0,
                        "shutdown_return_to_data_initial": shutdown_return_summary,
                        "plans": plan_summaries,
                    }
                    update_summary(summary_path, execution_summary)
                    send_stop_command(conn)
                except Exception:
                    if args.return_on_exit and args.history_mode == "demo":
                        try:
                            move_to_data_initial(
                                conn,
                                buffer,
                                initial_anchor,
                                last_commanded_tcp,
                                np.asarray(history_meta["source_initial_xyz_m"], dtype=np.float32),
                                log_dir,
                                args,
                                label="shutdown_return_after_error",
                            )
                        except Exception as return_exc:
                            print(f"Return-to-initial after error failed: {return_exc}", flush=True)
                    send_stop_command(conn)
                    raise
            send_stop_command(conn)
            buffer, _ok = drain_robot_messages(conn, buffer, time.monotonic() + 2.0)
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Run real-robot Module 3 random-goal inference and optional continuous execution."
    )
    parser.add_argument("--robot-ip", default="192.168.56.101", help="UR7e IP address")
    parser.add_argument("--robot-port", type=int, default=30002)
    parser.add_argument("--callback-ip", default="192.168.56.10", help="Host IP reachable from UR7e")
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=50004)
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT))
    parser.add_argument("--send-delay", type=float, default=0.5)
    parser.add_argument("--accept-timeout", type=float, default=15.0)
    parser.add_argument("--config", default=str(MODULE_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default=None, choices=["cpu", "cuda"])
    parser.add_argument("--ddim-steps", type=int, default=None)
    parser.add_argument("--sample-period-ms", type=float, default=10.0)
    parser.add_argument("--history-mode", choices=["demo", "live"], default="demo")
    parser.add_argument("--history-split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--history-demo-index", type=int, default=None)
    parser.add_argument("--history-current-index", type=int, default=None)
    parser.add_argument("--execute", action="store_true", help="Send the predicted trajectory to the robot")
    parser.add_argument("--execute-rate-hz", type=float, default=400.0)
    parser.add_argument("--num-inferences", type=int, default=0, help="0 means run until stopped")
    parser.add_argument("--execute-model-points", type=int, default=10)
    parser.add_argument("--goal-tolerance", type=float, default=0.0, help="0 disables automatic goal stop")
    parser.add_argument("--return-to-data-initial", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--return-on-exit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--return-speed", type=float, default=0.08)
    parser.add_argument("--return-tolerance", type=float, default=0.005)
    parser.add_argument(
        "--data-initial-json",
        default=str(WORKSPACE_ROOT / "ur7e_data_initial_tcp.json"),
    )
    parser.add_argument("--max-execute-speed", type=float, default=0.25)
    parser.add_argument("--max-execute-displacement", type=float, default=0.75)
    parser.add_argument("--ignore-speed-check", action="store_true")
    parser.add_argument("--goal-mode", choices=["definition", "box"], default="definition")
    parser.add_argument("--goal-box-low", nargs=3, type=float, default=[0.25, -0.45, 0.02])
    parser.add_argument("--goal-box-high", nargs=3, type=float, default=[0.65, 0.25, 0.35])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--log-dir", default=str(MODULE_ROOT / "outputs" / "real_robot_infer"))
    args = parser.parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
