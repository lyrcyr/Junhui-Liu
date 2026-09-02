#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import math
import os
import random
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
MODEL_ROOT = WORKSPACE_ROOT / "intent_diffusion_xPrediction"
DEFAULT_SCRIPT = SCRIPT_DIR / "ur7e_policy_following.script"
WRENCH_NAMES = ["fx", "fy", "fz", "tx", "ty", "tz"]
POSE_NAMES = ["tcp_x_m", "tcp_y_m", "tcp_z_m", "tcp_rx_rad", "tcp_ry_rad", "tcp_rz_rad"]


def import_policy_dependencies():
    cwd = Path.cwd()
    sys.path.insert(0, str(MODEL_ROOT))
    sys.path.insert(0, str(MODEL_ROOT / "scripts"))
    try:
        import torch
        from infer_ddim import (
            build_models,
            find_latest_checkpoint,
            load_checkpoint,
            load_normalization_from_checkpoint,
        )
        from src.datasets.trajectory_dataset import (
            denormalize_action,
            normalize_delta_delta_traj,
            normalize_delta_force,
            normalize_force,
            normalize_traj,
            to_previous_delta,
        )
        from src.trainers.evaluation import ddim_sample
        from src.trainers.scheduler import get_scheduler_cfg
        from src.utils.io import load_yaml
    finally:
        os.chdir(cwd)

    return {
        "torch": torch,
        "build_models": build_models,
        "find_latest_checkpoint": find_latest_checkpoint,
        "load_checkpoint": load_checkpoint,
        "load_normalization_from_checkpoint": load_normalization_from_checkpoint,
        "denormalize_action": denormalize_action,
        "normalize_delta_delta_traj": normalize_delta_delta_traj,
        "normalize_delta_force": normalize_delta_force,
        "normalize_force": normalize_force,
        "normalize_traj": normalize_traj,
        "to_previous_delta": to_previous_delta,
        "ddim_sample": ddim_sample,
        "get_scheduler_cfg": get_scheduler_cfg,
        "load_yaml": load_yaml,
    }


class IntentDiffusionPolicy:
    def __init__(
        self,
        config_path,
        checkpoint_path=None,
        device_name=None,
        compile_model=False,
    ):
        deps = import_policy_dependencies()
        self.deps = deps
        torch = deps["torch"]

        self.cfg = deps["load_yaml"](str(config_path))
        scheduler_cfg = deps["get_scheduler_cfg"](self.cfg)
        self.ddim_steps = int(scheduler_cfg.get("ddim_steps", 1))
        self.eta = float(scheduler_cfg.get("ddim_eta", 0.0))

        if device_name is None:
            device_name = self.cfg["train"]["device"]
        if device_name == "cuda" and not torch.cuda.is_available():
            print("CUDA is not available. Use CPU instead.")
            device_name = "cpu"
        self.device = torch.device(device_name)

        checkpoint_dir = MODEL_ROOT / self.cfg["paths"]["checkpoints"]
        self.checkpoint_path = checkpoint_path or deps["find_latest_checkpoint"](
            str(checkpoint_dir)
        )
        self.condition_encoder, self.diffusion = deps["build_models"](
            self.cfg,
            self.device,
        )
        checkpoint = deps["load_checkpoint"](
            self.checkpoint_path,
            self.condition_encoder,
            self.diffusion,
            self.device,
        )
        self.normalization = deps["load_normalization_from_checkpoint"](checkpoint)
        self.epoch = checkpoint.get("epoch", "unknown")
        self.hist_len = int(self.cfg["data"]["hist_len"])
        self.force_dim = int(self.cfg["data"]["force_dim"])
        self.traj_dim = int(self.cfg["data"]["traj_dim"])

        if compile_model:
            if not hasattr(torch, "compile"):
                raise RuntimeError("torch.compile is not available in this PyTorch build.")
            print("Compiling online inference modules with torch.compile...")
            self.condition_encoder = torch.compile(
                self.condition_encoder,
                mode="reduce-overhead",
            )
            self.diffusion.denoiser = torch.compile(
                self.diffusion.denoiser,
                mode="reduce-overhead",
            )

        self.force_tensor = torch.empty(
            (1, self.hist_len, self.force_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self.delta_force_tensor = torch.empty(
            (1, self.hist_len, self.force_dim),
            dtype=torch.float32,
            device=self.device,
        )

    def synchronize(self):
        torch = self.deps["torch"]
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def predict(self, force_hist, position_hist):
        torch = self.deps["torch"]
        force_hist = np.asarray(force_hist, dtype=np.float32)

        delta_force_hist = self.deps["to_previous_delta"](force_hist)
        force_norm = self.deps["normalize_force"](
            force_hist,
            self.normalization,
        ).astype(np.float32)
        delta_force_norm = self.deps["normalize_delta_force"](
            delta_force_hist,
            self.normalization,
        ).astype(np.float32)
        self.force_tensor[0].copy_(torch.from_numpy(force_norm))
        self.delta_force_tensor[0].copy_(torch.from_numpy(delta_force_norm))

        start = time.perf_counter()
        with torch.inference_mode():
            condition = self.condition_encoder(
                self.force_tensor,
                self.delta_force_tensor,
            )
            sample = self.deps["ddim_sample"](
                diffusion=self.diffusion,
                condition=condition,
                horizon=self.cfg["data"]["pred_len"],
                traj_dim=self.cfg["data"]["traj_dim"],
                ddim_steps=self.ddim_steps,
                eta=self.eta,
            )
            self.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        prediction_normalized = sample[0].detach().cpu().numpy()
        prediction_delta = self.deps["denormalize_action"](
            prediction_normalized,
            self.normalization,
        ).astype(np.float32)
        prediction_abs = np.full_like(prediction_delta, np.nan, dtype=np.float32)
        return prediction_abs, prediction_delta, elapsed_ms


@dataclass
class RobotSample:
    joint_angles: list
    tcp_pose: list
    calibrated_wrench: list
    wrench_offset: list
    control_force: list
    elapsed_time: float
    tick: int


@dataclass
class PredictionResult:
    plan_id: int
    launch_tick: int
    prediction_abs: np.ndarray
    prediction_delta: np.ndarray
    elapsed_ms: float


class AsyncInferenceWorker:
    def __init__(self, policy, hist_len, force_dim, traj_dim, warmup_repeats=8):
        self.policy = policy
        self.hist_len = hist_len
        self.force_dim = force_dim
        self.traj_dim = traj_dim
        self.warmup_repeats = warmup_repeats
        self.condition = threading.Condition()
        self.pending = False
        self.task = None
        self.result = None
        self.error = None
        self.stop_requested = False
        self.ready = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def can_launch(self):
        with self.condition:
            return not self.pending

    def launch(self, plan_id, launch_tick, force_hist, position_hist):
        with self.condition:
            if self.pending:
                return False
            self.pending = True
            self.error = None
            self.task = (
                plan_id,
                launch_tick,
                np.asarray(force_hist, dtype=np.float32).copy(),
                np.asarray(position_hist, dtype=np.float32).copy(),
            )
            self.condition.notify()
        return True

    def _warmup(self):
        if self.warmup_repeats <= 0:
            return

        force_hist = np.zeros((self.hist_len, self.force_dim), dtype=np.float32)
        position_hist = np.zeros((self.hist_len, self.traj_dim), dtype=np.float32)
        for _ in range(self.warmup_repeats):
            self.policy.predict(force_hist, position_hist)

    def _loop(self):
        try:
            self._warmup()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.ready = True
                self.condition.notify_all()
            return

        with self.condition:
            self.ready = True
            self.condition.notify_all()

        while True:
            with self.condition:
                while self.task is None and not self.stop_requested:
                    self.condition.wait()
                if self.stop_requested:
                    return
                task = self.task
                self.task = None

            plan_id, launch_tick, force_hist, position_hist = task
            try:
                prediction_abs, prediction_delta, elapsed_ms = self.policy.predict(
                    force_hist,
                    position_hist,
                )
                result = PredictionResult(
                    plan_id=plan_id,
                    launch_tick=launch_tick,
                    prediction_abs=prediction_abs,
                    prediction_delta=prediction_delta,
                    elapsed_ms=elapsed_ms,
                )
                with self.condition:
                    self.result = result
                    self.pending = False
            except Exception as exc:
                with self.condition:
                    self.error = exc
                    self.pending = False
            finally:
                with self.condition:
                    self.condition.notify_all()

    def wait_until_ready(self):
        with self.condition:
            while not self.ready:
                self.condition.wait()
            if self.error is not None:
                error = self.error
                self.error = None
                raise error

    def stop(self):
        with self.condition:
            self.stop_requested = True
            self.condition.notify_all()
        self.thread.join(timeout=1.0)

    def pop(self):
        with self.condition:
            if self.error is not None:
                error = self.error
                self.error = None
                raise error
            result = self.result
            self.result = None
            return result


class RollingTracker:
    def __init__(
        self,
        sample_period_s,
        hist_len,
        track_points_per_plan,
        overlap_points,
        max_policy_linear_speed,
        max_command_displacement,
        force_epsilon,
    ):
        self.sample_period_s = sample_period_s
        self.hist_len = hist_len
        self.track_points_per_plan = track_points_per_plan
        self.overlap_points = max(0, int(overlap_points))
        self.max_policy_linear_speed = max_policy_linear_speed
        self.max_command_displacement = max_command_displacement
        self.force_epsilon = force_epsilon
        self.active_prediction = None
        self.next_prediction_index = None
        self.blend_reference_abs = None
        self.blend_step = 0
        self.blend_total = 0
        self.sent_from_current_plan = 0
        self.last_command_delta = np.zeros(3, dtype=np.float32)
        self.last_plan_id = -1
        self.last_prediction_index = -1
        self.last_command_abs = np.zeros(3, dtype=np.float32)

    def force_is_active(self, force):
        return float(np.linalg.norm(force)) > self.force_epsilon

    def _build_overlap_reference(self, expected_anchor_abs):
        if (
            self.overlap_points <= 0
            or self.active_prediction is None
            or self.next_prediction_index is None
        ):
            return None

        references = []
        for step in range(self.overlap_points):
            reference_abs = expected_anchor_abs
            old_index = self.next_prediction_index + step
            if old_index < len(self.active_prediction.prediction_abs):
                candidate_abs = self.active_prediction.prediction_abs[old_index]
                if np.all(np.isfinite(candidate_abs)):
                    reference_abs = candidate_abs
            references.append(np.asarray(reference_abs, dtype=np.float32).copy())
        return np.asarray(references, dtype=np.float32)

    def load_prediction(self, result, current_tick, expected_anchor_abs):
        offset = max(1, current_tick - result.launch_tick)
        if offset >= len(result.prediction_delta):
            offset = len(result.prediction_delta) - 1
        expected_anchor_abs = np.asarray(expected_anchor_abs, dtype=np.float32)
        if not np.all(np.isfinite(expected_anchor_abs)):
            raise RuntimeError("POLICY_EXPECTED_ANCHOR_NONFINITE")

        overlap_reference_abs = self._build_overlap_reference(expected_anchor_abs)

        # Anchor the new policy block on the expected command trajectory at the
        # policy boundary, not on noisy/lagged actual TCP feedback.
        prediction_abs = np.full_like(result.prediction_delta, np.nan, dtype=np.float32)
        prediction_abs[offset:] = (
            expected_anchor_abs
            + np.cumsum(result.prediction_delta[offset:], axis=0)
        )
        result.prediction_abs = prediction_abs
        self.active_prediction = result
        self.next_prediction_index = offset
        available_new_points = len(result.prediction_abs) - offset
        if overlap_reference_abs is not None and available_new_points > 0:
            self.blend_reference_abs = overlap_reference_abs
            self.blend_total = min(
                self.overlap_points,
                len(overlap_reference_abs),
                available_new_points,
            )
            self.blend_step = 0
        else:
            self.blend_reference_abs = None
            self.blend_total = 0
            self.blend_step = 0
        self.sent_from_current_plan = 0
        return offset

    def should_launch_next(self, active, history_ready, worker_ready):
        if not active or not history_ready or not worker_ready:
            return False
        if self.active_prediction is None:
            return True
        launch_points = max(1, self.track_points_per_plan - self.overlap_points)
        return self.sent_from_current_plan >= launch_points

    def next_command(self, initial_tcp_xyz):
        if self.active_prediction is None or self.next_prediction_index is None:
            self.last_plan_id = -1
            self.last_prediction_index = -1
            self.last_command_abs = initial_tcp_xyz + self.last_command_delta
            return self.last_command_delta

        if self.next_prediction_index >= len(self.active_prediction.prediction_abs):
            self.last_plan_id = self.active_prediction.plan_id
            self.last_prediction_index = len(self.active_prediction.prediction_abs) - 1
            self.last_command_abs = initial_tcp_xyz + self.last_command_delta
            self.sent_from_current_plan += 1
            return self.last_command_delta

        used_index = self.next_prediction_index
        target_abs = self.active_prediction.prediction_abs[self.next_prediction_index]
        if self.blend_step < self.blend_total and self.blend_reference_abs is not None:
            old_target_abs = self.blend_reference_abs[self.blend_step]
            alpha = float(self.blend_step + 1) / float(self.blend_total)
            target_abs = old_target_abs * (1.0 - alpha) + target_abs * alpha
            self.blend_step += 1
        command_delta = target_abs - initial_tcp_xyz
        self.check_command_safety(command_delta)
        self.last_command_delta = command_delta.astype(np.float32)
        self.last_command_abs = target_abs.astype(np.float32)
        self.last_plan_id = self.active_prediction.plan_id
        self.last_prediction_index = used_index
        self.next_prediction_index += 1
        self.sent_from_current_plan += 1
        return self.last_command_delta

    def hold_position(self, command_delta, command_abs):
        self.active_prediction = None
        self.next_prediction_index = None
        self.blend_reference_abs = None
        self.blend_step = 0
        self.blend_total = 0
        self.sent_from_current_plan = 0
        self.last_command_delta = np.asarray(command_delta, dtype=np.float32)
        self.last_plan_id = -1
        self.last_prediction_index = -1
        self.last_command_abs = np.asarray(command_abs, dtype=np.float32)
        return self.last_command_delta

    def check_command_safety(self, command_delta):
        if not np.all(np.isfinite(command_delta)):
            raise RuntimeError("POLICY_COMMAND_NONFINITE")

        step = command_delta - self.last_command_delta
        speed = float(np.linalg.norm(step) / self.sample_period_s)
        if speed > self.max_policy_linear_speed:
            raise RuntimeError(
                "POLICY_DELTA_SPEED_LIMIT,"
                f"{speed:.9f},LIMIT,{self.max_policy_linear_speed:.9f}"
            )

        displacement = float(np.linalg.norm(command_delta))
        if displacement > self.max_command_displacement:
            raise RuntimeError(
                "POLICY_DISPLACEMENT_LIMIT,"
                f"{displacement:.9f},LIMIT,{self.max_command_displacement:.9f}"
            )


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


def format_robot_error(payload):
    if not payload:
        return "UNKNOWN"

    summary = ",".join(payload)
    if len(payload) < 3:
        return summary

    values = {}
    index = 2
    while index + 1 < len(payload):
        values[payload[index]] = payload[index + 1]
        index += 2

    actual_speed = values.get("ACTUAL_TCP_SPEED")
    limit = values.get("LIMIT")
    error_speed = values.get("ERROR_SPEED")
    if actual_speed is None and payload[0] == "TCP_SPEED_LIMIT":
        actual_speed = payload[1]
    if limit is None and payload[0] in ("POLICY_DELTA_SPEED_LIMIT", "TCP_SPEED_LIMIT"):
        limit = "0.8"

    details = []
    if actual_speed is not None:
        details.append(f"actual_speed={actual_speed} m/s")
    if limit is not None:
        details.append(f"limit={limit} m/s")
    if error_speed is not None:
        details.append(f"error_speed={error_speed} m/s")

    if details:
        return f"{summary} ({', '.join(details)})"
    return summary


def create_log_file(log_dir):
    log_path = log_dir / "ur7e_policy_following.txt"
    columns = [
        "tick",
        "time_s_ms",
        "tcp_x_m",
        "tcp_y_m",
        "tcp_z_m",
        "fx_N",
        "fy_N",
        "fz_N",
        "tx_Nm",
        "ty_Nm",
        "tz_Nm",
        "control_fx_N",
        "control_fy_N",
        "control_fz_N",
        "command_dx_m",
        "command_dy_m",
        "command_dz_m",
        "command_x_m",
        "command_y_m",
        "command_z_m",
        "policy_target_x_m",
        "policy_target_y_m",
        "policy_target_z_m",
        "switch_target_jump_m",
        "plan_id",
        "prediction_index",
        "inference_elapsed_ms",
    ]
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(",".join(columns) + "\n")
    return log_path


def create_prediction_file(log_dir):
    prediction_path = log_dir / "ur7e_policy_predictions.txt"
    columns = [
        "plan_id",
        "launch_tick",
        "future_index",
        "future_time_ms",
        "pred_x_m",
        "pred_y_m",
        "pred_z_m",
        "delta_x_m",
        "delta_y_m",
        "delta_z_m",
        "inference_elapsed_ms",
    ]
    with prediction_path.open("w", encoding="utf-8") as prediction_file:
        prediction_file.write(",".join(columns) + "\n")
    return prediction_path


def create_rejected_prediction_file(log_dir):
    rejected_path = log_dir / "rejected_policy_predictions.txt"
    columns = [
        "plan_id",
        "time_s",
        "reason",
        "future_index",
        "future_time_ms",
        "pred_x_m",
        "pred_y_m",
        "pred_z_m",
    ]
    with rejected_path.open("w", encoding="utf-8") as rejected_file:
        rejected_file.write(",".join(columns) + "\n")
    return rejected_path


def create_initial_state_file(log_dir):
    return log_dir / "ur7e_policy_initial_state.txt"


def save_initial_state(path, joint_angles, tcp_pose):
    with path.open("w", encoding="utf-8") as state_file:
        state_file.write("name,value\n")
        for name, value in zip(
            [
                "shoulder_pan_rad",
                "shoulder_lift_rad",
                "elbow_rad",
                "wrist_1_rad",
                "wrist_2_rad",
                "wrist_3_rad",
            ],
            joint_angles,
        ):
            state_file.write(f"{name},{value:.9f}\n")
        for name, value in zip(POSE_NAMES, tcp_pose):
            state_file.write(f"{name},{value:.9f}\n")


def format_elapsed_time(elapsed_time):
    total_ms = int(round(elapsed_time * 1000.0))
    seconds = total_ms // 1000
    milliseconds = total_ms % 1000
    return f"{seconds}:{milliseconds:03d}"


def append_prediction(prediction_path, result, sample_period_s):
    with prediction_path.open("a", encoding="utf-8") as prediction_file:
        for future_index, (pred_abs, pred_delta) in enumerate(
            zip(result.prediction_abs, result.prediction_delta)
        ):
            values = [
                result.plan_id,
                result.launch_tick,
                future_index,
                (future_index + 1) * sample_period_s * 1000.0,
                pred_abs[0],
                pred_abs[1],
                pred_abs[2],
                pred_delta[0],
                pred_delta[1],
                pred_delta[2],
                result.elapsed_ms,
            ]
            prediction_file.write(
                ",".join(f"{float(value):.9f}" for value in values) + "\n"
            )


def append_rejected_prediction(rejected_path, tracker, time_s, reason, sample_period_s):
    result = tracker.active_prediction
    if result is None:
        return

    reason = str(reason).replace(",", ";")
    with rejected_path.open("a", encoding="utf-8") as rejected_file:
        for future_index, pred_abs in enumerate(result.prediction_abs):
            values = [
                result.plan_id,
                time_s,
                reason,
                future_index,
                (future_index + 1) * sample_period_s * 1000.0,
                pred_abs[0],
                pred_abs[1],
                pred_abs[2],
            ]
            rejected_file.write(
                ",".join(
                    str(value) if isinstance(value, str) else f"{float(value):.9f}"
                    for value in values
                )
                + "\n"
            )


def append_log(
    log_path,
    sample,
    command_delta,
    command_abs,
    policy_target_abs,
    switch_target_jump_m,
    plan_id,
    prediction_index,
    inference_elapsed_ms,
):
    values = (
        [sample.tick, format_elapsed_time(sample.elapsed_time)]
        + sample.tcp_pose[:3]
        + sample.calibrated_wrench
        + sample.control_force
        + list(command_delta)
        + list(command_abs)
        + list(policy_target_abs)
        + [switch_target_jump_m]
        + [plan_id, prediction_index, inference_elapsed_ms]
    )
    line = ",".join(
        value if isinstance(value, str) else f"{float(value):.9f}" for value in values
    )
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(line + "\n")


def parse_elapsed_time(value):
    if ":" in value:
        seconds, milliseconds = value.split(":", 1)
        return int(seconds) + int(milliseconds) / 1000.0
    return float(value)


def plot_inference_tracking_windows(
    log_path,
    output_path,
    jump_summary_path,
    count=6,
    window_s=0.1,
    seed=None,
):
    rows = []
    with log_path.open("r", encoding="utf-8", newline="") as log_file:
        reader = csv.DictReader(log_file)
        for row in reader:
            rows.append(row)

    if len(rows) < 2:
        print("No enough tracking samples, skip inference tracking plot.")
        return None, None

    times = np.asarray([parse_elapsed_time(row["time_s_ms"]) for row in rows], dtype=float)
    actual = np.asarray(
        [[float(row["tcp_x_m"]), float(row["tcp_y_m"]), float(row["tcp_z_m"])] for row in rows],
        dtype=float,
    )
    command = np.asarray(
        [
            [float(row["command_x_m"]), float(row["command_y_m"]), float(row["command_z_m"])]
            for row in rows
        ],
        dtype=float,
    )
    policy_target = np.asarray(
        [
            [
                float(row["policy_target_x_m"]),
                float(row["policy_target_y_m"]),
                float(row["policy_target_z_m"]),
            ]
            for row in rows
        ],
        dtype=float,
    )
    plan_ids = np.asarray([int(float(row["plan_id"])) for row in rows], dtype=int)
    switch_jumps = np.asarray(
        [
            float(row["switch_target_jump_m"])
            if row.get("switch_target_jump_m") not in (None, "", "nan")
            else math.nan
            for row in rows
        ],
        dtype=float,
    )

    switch_indices = []
    previous_plan_id = -1
    for index, plan_id in enumerate(plan_ids):
        if plan_id >= 0 and plan_id != previous_plan_id:
            switch_indices.append(index)
        previous_plan_id = plan_id

    if not switch_indices:
        print("No inference switch samples, skip inference tracking plot.")
        return None, None

    rng = random.Random(seed)
    if len(switch_indices) <= count:
        start_indices = switch_indices
    else:
        start_indices = sorted(rng.sample(switch_indices, count))

    jump_rows = []
    for index in switch_indices:
        jump_m = switch_jumps[index]
        if not np.isfinite(jump_m):
            jump_m = float(np.linalg.norm(policy_target[index] - command[index - 1])) if index > 0 else 0.0
        jump_rows.append(
            {
                "plan_id": plan_ids[index],
                "time_s": times[index],
                "switch_target_jump_m": jump_m,
                "switch_target_jump_mm": jump_m * 1000.0,
            }
        )

    with jump_summary_path.open("w", encoding="utf-8") as summary_file:
        summary_file.write("plan_id,time_s,switch_target_jump_m,switch_target_jump_mm\n")
        for item in jump_rows:
            summary_file.write(
                f"{item['plan_id']},{item['time_s']:.6f},"
                f"{item['switch_target_jump_m']:.9f},"
                f"{item['switch_target_jump_mm']:.3f}\n"
            )

    jump_mm_values = np.asarray([item["switch_target_jump_mm"] for item in jump_rows], dtype=float)
    jump_summary = {
        "count": int(len(jump_mm_values)),
        "mean_mm": float(np.mean(jump_mm_values)) if len(jump_mm_values) else math.nan,
        "p95_mm": float(np.percentile(jump_mm_values, 95)) if len(jump_mm_values) else math.nan,
        "max_mm": float(np.max(jump_mm_values)) if len(jump_mm_values) else math.nan,
    }

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, skip inference tracking plot.")
        return None, jump_summary

    fig = plt.figure(figsize=(15, 14))
    fig.suptitle(
        "Actual TCP vs Policy Target After Inference Switch "
        f"(random {window_s * 1000:.0f} ms windows)"
    )

    for plot_index, start_index in enumerate(start_indices, start=1):
        end_time = times[start_index] + window_s
        end_index = int(np.searchsorted(times, end_time, side="right"))
        if end_index <= start_index + 1:
            continue

        axis = fig.add_subplot(4, 3, plot_index, projection="3d")
        axis_xy = fig.add_subplot(4, 3, plot_index + 6)
        actual_window = actual[start_index:end_index]
        command_window = command[start_index:end_index]
        target_window = policy_target[start_index:end_index]
        jump_mm = switch_jumps[start_index] * 1000.0
        if not np.isfinite(jump_mm):
            jump_mm = float(np.linalg.norm(target_window[0] - command[start_index - 1]) * 1000.0) if start_index > 0 else 0.0
        axis.plot(
            actual_window[:, 0],
            actual_window[:, 1],
            actual_window[:, 2],
            linewidth=1.4,
            label="actual TCP",
        )
        axis.plot(
            command_window[:, 0],
            command_window[:, 1],
            command_window[:, 2],
            linewidth=1.2,
            label="sent command",
        )
        axis.plot(
            target_window[:, 0],
            target_window[:, 1],
            target_window[:, 2],
            linewidth=1.0,
            linestyle="--",
            label="policy target",
        )
        axis.scatter(
            actual_window[0, 0],
            actual_window[0, 1],
            actual_window[0, 2],
            s=16,
            label="switch",
        )
        axis.set_title(
            f"plan {plan_ids[start_index]}, t={times[start_index]:.3f}s, "
            f"jump {jump_mm:.2f} mm"
        )
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)")
        axis.set_zlabel("Z (m)")
        axis.legend(loc="best")

        axis_xy.plot(
            actual_window[:, 0],
            actual_window[:, 1],
            linewidth=1.4,
            label="actual TCP",
        )
        axis_xy.plot(
            command_window[:, 0],
            command_window[:, 1],
            linewidth=1.2,
            label="sent command",
        )
        axis_xy.plot(
            target_window[:, 0],
            target_window[:, 1],
            linewidth=1.0,
            linestyle="--",
            label="policy target",
        )
        axis_xy.scatter(actual_window[0, 0], actual_window[0, 1], s=16, label="switch")
        axis_xy.set_title(f"plan {plan_ids[start_index]} XY projection")
        axis_xy.set_xlabel("X (m)")
        axis_xy.set_ylabel("Y (m)")
        axis_xy.grid(True, alpha=0.3)
        axis_xy.axis("equal")
        axis_xy.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path, jump_summary


def plot_interaction_trajectory(
    log_path,
    prediction_path,
    rejected_prediction_path,
    output_path,
):
    rows = []
    with log_path.open("r", encoding="utf-8", newline="") as log_file:
        reader = csv.DictReader(log_file)
        for row in reader:
            rows.append(row)

    if len(rows) < 2:
        print("No enough tracking samples, skip interaction trajectory plot.")
        return None

    times = np.asarray([parse_elapsed_time(row["time_s_ms"]) for row in rows], dtype=float)
    tcp = np.asarray(
        [[float(row["tcp_x_m"]), float(row["tcp_y_m"]), float(row["tcp_z_m"])] for row in rows],
        dtype=float,
    )
    control_force = np.asarray(
        [
            [
                float(row["control_fx_N"]),
                float(row["control_fy_N"]),
                float(row["control_fz_N"]),
            ]
            for row in rows
        ],
        dtype=float,
    )
    delta_tcp_mm = (tcp - tcp[0]) * 1000.0
    plan_ids = np.asarray([int(float(row["plan_id"])) for row in rows], dtype=int)
    prediction_indices = np.asarray(
        [int(float(row["prediction_index"])) for row in rows],
        dtype=int,
    )

    plan_switch = {}
    previous_plan_id = -1
    for index, plan_id in enumerate(plan_ids):
        if plan_id >= 0 and plan_id != previous_plan_id:
            plan_switch[plan_id] = {
                "time": times[index],
                "index": index,
                "prediction_index": max(prediction_indices[index], 0),
            }
        previous_plan_id = plan_id
    switch_times = [item["time"] for _, item in sorted(plan_switch.items())]
    switch_indices = [item["index"] for _, item in sorted(plan_switch.items())]

    prediction_by_plan = {}
    if prediction_path.exists():
        with prediction_path.open("r", encoding="utf-8", newline="") as prediction_file:
            reader = csv.DictReader(prediction_file)
            for row in reader:
                plan_id = int(float(row["plan_id"]))
                prediction_by_plan.setdefault(plan_id, []).append(
                    {
                        "future_index": int(float(row["future_index"])),
                        "position": np.asarray(
                            [
                                float(row["pred_x_m"]),
                                float(row["pred_y_m"]),
                                float(row["pred_z_m"]),
                            ],
                            dtype=float,
                        ),
                    }
                )

    rejected_by_plan = {}
    if rejected_prediction_path.exists():
        with rejected_prediction_path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as rejected_file:
            reader = csv.DictReader(rejected_file)
            for row in reader:
                plan_id = int(float(row["plan_id"]))
                rejected_by_plan.setdefault(plan_id, []).append(
                    {
                        "time": float(row["time_s"]),
                        "reason": row["reason"],
                        "future_index": int(float(row["future_index"])),
                        "position": np.asarray(
                            [
                                float(row["pred_x_m"]),
                                float(row["pred_y_m"]),
                                float(row["pred_z_m"]),
                            ],
                            dtype=float,
                        ),
                    }
                )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, skip interaction trajectory plot.")
        return None

    fig = plt.figure(figsize=(15, 12))
    fig.suptitle("Interaction Trajectory")
    grid = fig.add_gridspec(3, 2)

    axis_3d = fig.add_subplot(grid[0, 0], projection="3d")
    axis_3d.plot(tcp[:, 0], tcp[:, 1], tcp[:, 2], linewidth=1.3)
    axis_3d.scatter(tcp[0, 0], tcp[0, 1], tcp[0, 2], s=24, label="start")
    axis_3d.scatter(tcp[-1, 0], tcp[-1, 1], tcp[-1, 2], s=24, label="end")
    if switch_indices:
        axis_3d.scatter(
            tcp[switch_indices, 0],
            tcp[switch_indices, 1],
            tcp[switch_indices, 2],
            s=12,
            color="#f97316",
            label="policy switch",
        )
    axis_3d.set_title("Actual TCP Path")
    axis_3d.set_xlabel("X (m)")
    axis_3d.set_ylabel("Y (m)")
    axis_3d.set_zlabel("Z (m)")
    axis_3d.legend(loc="best")

    axis_xy = fig.add_subplot(grid[0, 1])
    axis_xy.plot(tcp[:, 0], tcp[:, 1], linewidth=1.3)
    axis_xy.scatter(tcp[0, 0], tcp[0, 1], s=24, label="start")
    axis_xy.scatter(tcp[-1, 0], tcp[-1, 1], s=24, label="end")
    if switch_indices:
        axis_xy.scatter(
            tcp[switch_indices, 0],
            tcp[switch_indices, 1],
            s=12,
            color="#f97316",
            label="policy switch",
        )
    axis_xy.set_title("Actual TCP XY Projection")
    axis_xy.set_xlabel("X (m)")
    axis_xy.set_ylabel("Y (m)")
    axis_xy.grid(True, alpha=0.3)
    axis_xy.axis("equal")
    axis_xy.legend(loc="best")

    axis_pos = fig.add_subplot(grid[1, :])
    colors = ["#2563eb", "#dc2626", "#16a34a"]
    for dim, name in enumerate(["x", "y", "z"]):
        axis_pos.plot(
            times,
            delta_tcp_mm[:, dim],
            linewidth=1.1,
            color=colors[dim],
            label=f"actual {name}",
        )
    for switch_time in switch_times:
        axis_pos.axvline(
            switch_time,
            color="0.25",
            linestyle=":",
            linewidth=0.7,
            alpha=0.75,
        )

    prediction_label_added = False
    for plan_id, predictions in sorted(prediction_by_plan.items()):
        if plan_id not in plan_switch:
            continue

        predictions = sorted(predictions, key=lambda item: item["future_index"])
        switch = plan_switch[plan_id]
        switch_time = switch["time"]
        switch_prediction_index = switch["prediction_index"]
        pred_times = np.asarray(
            [
                switch_time + (item["future_index"] - switch_prediction_index) * 0.01
                for item in predictions
            ],
            dtype=float,
        )
        pred_positions = np.asarray([item["position"] for item in predictions], dtype=float)
        pred_delta_mm = (pred_positions - tcp[0]) * 1000.0

        for dim in range(3):
            axis_pos.plot(
                pred_times,
                pred_delta_mm[:, dim],
                linestyle="--",
                linewidth=0.8,
                alpha=0.28,
                color=colors[dim],
                label="200 ms predictions" if not prediction_label_added and dim == 0 else None,
            )
        prediction_label_added = True

    rejected_label_added = False
    for plan_id, predictions in sorted(rejected_by_plan.items()):
        predictions = sorted(predictions, key=lambda item: item["future_index"])
        if not predictions:
            continue

        reject_time = predictions[0]["time"]
        pred_times = np.asarray(
            [reject_time + item["future_index"] * 0.01 for item in predictions],
            dtype=float,
        )
        pred_positions = np.asarray([item["position"] for item in predictions], dtype=float)
        pred_delta_mm = (pred_positions - tcp[0]) * 1000.0

        for dim in range(3):
            axis_pos.plot(
                pred_times,
                pred_delta_mm[:, dim],
                linestyle="-.",
                linewidth=1.2,
                alpha=0.75,
                color=colors[dim],
                label=(
                    "rejected speed-limit policy"
                    if not rejected_label_added and dim == 0
                    else None
                ),
            )
        rejected_label_added = True

    axis_pos.set_title("TCP Displacement With 200 ms Predictions")
    axis_pos.set_xlabel("Time (s)")
    axis_pos.set_ylabel("Displacement (mm)")
    axis_pos.grid(True, alpha=0.3)
    axis_pos.legend(loc="best")

    axis_force = fig.add_subplot(grid[2, :], sharex=axis_pos)
    for dim, name in enumerate(["fx", "fy", "fz"]):
        axis_force.plot(times, control_force[:, dim], linewidth=1.1, label=name)
    for switch_time in switch_times:
        axis_force.axvline(
            switch_time,
            color="0.25",
            linestyle=":",
            linewidth=0.7,
            alpha=0.75,
        )
    axis_force.set_title("Deadbanded Interaction Force")
    axis_force.set_xlabel("Time (s)")
    axis_force.set_ylabel("Force (N)")
    axis_force.grid(True, alpha=0.3)
    axis_force.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_force_active_delta_x_windows(
    log_path,
    output_path,
    count=6,
    window_s=1.0,
    seed=None,
    force_epsilon=1e-6,
):
    rows = []
    with log_path.open("r", encoding="utf-8", newline="") as log_file:
        reader = csv.DictReader(log_file)
        for row in reader:
            rows.append(row)

    if len(rows) < 2:
        print("No enough tracking samples, skip force-active delta-x plot.")
        return None

    times = np.asarray([parse_elapsed_time(row["time_s_ms"]) for row in rows], dtype=float)
    tcp = np.asarray(
        [[float(row["tcp_x_m"]), float(row["tcp_y_m"]), float(row["tcp_z_m"])] for row in rows],
        dtype=float,
    )
    command = np.asarray(
        [
            [float(row["command_x_m"]), float(row["command_y_m"]), float(row["command_z_m"])]
            for row in rows
        ],
        dtype=float,
    )
    policy_target = np.asarray(
        [
            [
                float(row["policy_target_x_m"]),
                float(row["policy_target_y_m"]),
                float(row["policy_target_z_m"]),
            ]
            for row in rows
        ],
        dtype=float,
    )
    control_force = np.asarray(
        [
            [
                float(row["control_fx_N"]),
                float(row["control_fy_N"]),
                float(row["control_fz_N"]),
            ]
            for row in rows
        ],
        dtype=float,
    )
    plan_ids = np.asarray([int(float(row["plan_id"])) for row in rows], dtype=int)
    force_norm = np.linalg.norm(control_force, axis=1)
    active_indices = np.where(force_norm > force_epsilon)[0]
    if len(active_indices) == 0:
        print("No nonzero-force samples, skip force-active delta-x plot.")
        return None

    first_active_time = times[int(active_indices[0])]
    latest_start = times[-1] - window_s
    valid_indices = [
        index
        for index, time_s in enumerate(times)
        if time_s >= first_active_time
        and time_s <= latest_start
        and force_norm[index] > force_epsilon
    ]
    if not valid_indices:
        print(
            f"No nonzero-force window with duration {window_s:.3f}s, "
            "skip force-active delta-x plot."
        )
        return None

    rng = random.Random(seed)
    if len(valid_indices) <= count:
        start_indices = valid_indices
    else:
        start_indices = sorted(rng.sample(valid_indices, count))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, skip force-active delta-x plot.")
        return None

    fig = plt.figure(figsize=(3.6 * count, 20.0))
    fig.suptitle(
        "Frame Delta X, Window-Relative Delta X, 3D/XY Tracking, Interaction Force, "
        "and Total Force "
        f"(random {window_s:.1f}s windows after force becomes nonzero)"
    )
    axes_dx = []
    axes_rel_dx = []
    axes_traj = []
    axes_xy = []
    axes_force = []
    axes_force_norm = []
    for plot_index in range(count):
        axes_dx.append(fig.add_subplot(6, count, plot_index + 1))
        axes_rel_dx.append(fig.add_subplot(6, count, count + plot_index + 1))
        axes_traj.append(
            fig.add_subplot(6, count, 2 * count + plot_index + 1, projection="3d")
        )
        axes_xy.append(fig.add_subplot(6, count, 3 * count + plot_index + 1))
        axes_force.append(fig.add_subplot(6, count, 4 * count + plot_index + 1))
        axes_force_norm.append(fig.add_subplot(6, count, 5 * count + plot_index + 1))

    for plot_index in range(count):
        if plot_index >= len(start_indices):
            axes_dx[plot_index].axis("off")
            axes_rel_dx[plot_index].axis("off")
            axes_traj[plot_index].axis("off")
            axes_xy[plot_index].axis("off")
            axes_force[plot_index].axis("off")
            axes_force_norm[plot_index].axis("off")
            continue

        start_index = start_indices[plot_index]
        end_time = times[start_index] + window_s
        end_index = int(np.searchsorted(times, end_time, side="right"))
        if end_index <= start_index + 1:
            axes_dx[plot_index].axis("off")
            axes_rel_dx[plot_index].axis("off")
            axes_traj[plot_index].axis("off")
            axes_xy[plot_index].axis("off")
            axes_force[plot_index].axis("off")
            axes_force_norm[plot_index].axis("off")
            continue

        window_times = times[start_index:end_index] - times[start_index]
        base_position = tcp[start_index]
        actual_window = tcp[start_index:end_index]
        command_window = command[start_index:end_index]
        policy_window = policy_target[start_index:end_index]
        actual_rel_x_mm = (actual_window[:, 0] - base_position[0]) * 1000.0
        command_rel_x_mm = (command_window[:, 0] - base_position[0]) * 1000.0
        policy_rel_x_mm = (policy_window[:, 0] - base_position[0]) * 1000.0
        actual_dx_mm = np.diff(actual_window[:, 0], prepend=actual_window[0, 0]) * 1000.0
        command_dx_mm = (
            np.diff(command_window[:, 0], prepend=command_window[0, 0]) * 1000.0
        )
        policy_dx_mm = (
            np.diff(policy_window[:, 0], prepend=policy_window[0, 0]) * 1000.0
        )
        force_window = control_force[start_index:end_index]
        force_norm_window = np.linalg.norm(force_window, axis=1)
        plan_window = plan_ids[start_index:end_index]

        axis_dx = axes_dx[plot_index]
        axis_rel_dx = axes_rel_dx[plot_index]
        axis_traj = axes_traj[plot_index]
        axis_xy = axes_xy[plot_index]
        axis_force = axes_force[plot_index]
        axis_force_norm = axes_force_norm[plot_index]

        axis_dx.plot(window_times, actual_dx_mm, linewidth=1.2, label="actual TCP")
        axis_dx.plot(window_times, command_dx_mm, linewidth=1.1, label="sent command")
        axis_dx.plot(
            window_times,
            policy_dx_mm,
            linewidth=1.0,
            linestyle="--",
            label="policy target",
        )

        local_switches = []
        previous_plan_id = plan_window[0]
        for local_index, plan_id in enumerate(plan_window[1:], start=1):
            if plan_id >= 0 and plan_id != previous_plan_id:
                switch_time = window_times[local_index]
                jump_mm = abs(
                    policy_rel_x_mm[local_index] - command_rel_x_mm[local_index - 1]
                )
                local_switches.append((local_index, switch_time, jump_mm))
                axis_dx.axvline(switch_time, color="0.25", linestyle=":", linewidth=0.8)
                axis_dx.scatter(
                    [switch_time],
                    [policy_dx_mm[local_index]],
                    color="#dc2626",
                    s=16,
                    zorder=3,
                )
                axis_dx.text(
                    switch_time,
                    policy_dx_mm[local_index],
                    f"{jump_mm:.1f}mm",
                    fontsize=7,
                    color="#dc2626",
                    rotation=90,
                    va="bottom",
                )
            previous_plan_id = plan_id

        axis_dx.set_title(
            f"{times[start_index]:.2f}-{times[end_index - 1]:.2f}s"
        )
        axis_dx.set_ylabel("Frame Delta X (mm)")
        axis_dx.grid(True, alpha=0.3)
        if plot_index == 0:
            axis_dx.legend(loc="best", fontsize=8)

        axis_rel_dx.plot(
            window_times,
            actual_rel_x_mm,
            linewidth=1.2,
            label="actual TCP",
        )
        axis_rel_dx.plot(
            window_times,
            command_rel_x_mm,
            linewidth=1.1,
            label="sent command",
        )
        axis_rel_dx.plot(
            window_times,
            policy_rel_x_mm,
            linewidth=1.0,
            linestyle="--",
            label="policy target",
        )
        axis_rel_dx.set_ylabel("Window Delta X (mm)")
        axis_rel_dx.grid(True, alpha=0.3)
        if plot_index == 0:
            axis_rel_dx.legend(loc="best", fontsize=8)
        for local_index, switch_time, _ in local_switches:
            axis_rel_dx.axvline(
                switch_time,
                color="0.25",
                linestyle=":",
                linewidth=0.8,
                alpha=0.75,
            )
            axis_rel_dx.scatter(
                [switch_time],
                [policy_rel_x_mm[local_index]],
                color="#dc2626",
                s=16,
                zorder=3,
            )

        actual_rel_mm = (actual_window - base_position) * 1000.0
        command_rel_mm = (command_window - base_position) * 1000.0
        policy_rel_mm = (policy_window - base_position) * 1000.0
        axis_traj.plot(
            actual_rel_mm[:, 0],
            actual_rel_mm[:, 1],
            actual_rel_mm[:, 2],
            linewidth=1.2,
            label="actual TCP",
        )
        axis_traj.plot(
            command_rel_mm[:, 0],
            command_rel_mm[:, 1],
            command_rel_mm[:, 2],
            linewidth=1.0,
            label="sent command",
        )
        axis_traj.plot(
            policy_rel_mm[:, 0],
            policy_rel_mm[:, 1],
            policy_rel_mm[:, 2],
            linewidth=1.0,
            linestyle="--",
            label="policy target",
        )
        axis_traj.scatter(
            actual_rel_mm[0, 0],
            actual_rel_mm[0, 1],
            actual_rel_mm[0, 2],
            s=14,
        )
        if local_switches:
            switch_local_indices = [item[0] for item in local_switches]
            axis_traj.scatter(
                actual_rel_mm[switch_local_indices, 0],
                actual_rel_mm[switch_local_indices, 1],
                actual_rel_mm[switch_local_indices, 2],
                s=12,
                color="#dc2626",
                label="policy switch",
            )
        axis_traj.set_title("3D Tracking")
        axis_traj.set_xlabel("X (mm)")
        axis_traj.set_ylabel("Y (mm)")
        axis_traj.set_zlabel("Z (mm)")
        if plot_index == 0:
            axis_traj.legend(loc="best", fontsize=8)

        axis_xy.plot(
            actual_rel_mm[:, 0],
            actual_rel_mm[:, 1],
            linewidth=1.2,
            label="actual TCP",
        )
        axis_xy.plot(
            command_rel_mm[:, 0],
            command_rel_mm[:, 1],
            linewidth=1.0,
            label="sent command",
        )
        axis_xy.plot(
            policy_rel_mm[:, 0],
            policy_rel_mm[:, 1],
            linewidth=1.0,
            linestyle="--",
            label="policy target",
        )
        axis_xy.scatter(actual_rel_mm[0, 0], actual_rel_mm[0, 1], s=14)
        if local_switches:
            axis_xy.scatter(
                actual_rel_mm[switch_local_indices, 0],
                actual_rel_mm[switch_local_indices, 1],
                s=12,
                color="#dc2626",
                label="policy switch",
            )
        axis_xy.set_title("XY Tracking")
        axis_xy.set_xlabel("X (mm)")
        axis_xy.set_ylabel("Y (mm)")
        axis_xy.grid(True, alpha=0.3)
        axis_xy.axis("equal")
        if plot_index == 0:
            axis_xy.legend(loc="best", fontsize=8)

        for dim, name in enumerate(["fx", "fy", "fz"]):
            axis_force.plot(window_times, force_window[:, dim], linewidth=1.0, label=name)
        axis_force.set_xlabel("Time (s)")
        axis_force.set_ylabel("Force (N)")
        axis_force.grid(True, alpha=0.3)
        if plot_index == 0:
            axis_force.legend(loc="best", fontsize=8)
        for local_index, switch_time, _ in local_switches:
            axis_force.axvline(
                switch_time,
                color="0.25",
                linestyle=":",
                linewidth=0.8,
                alpha=0.75,
            )
            axis_force.scatter(
                [switch_time] * 3,
                force_window[local_index, :],
                color="#dc2626",
                s=12,
                zorder=3,
            )

        axis_force_norm.plot(
            window_times,
            force_norm_window,
            linewidth=1.1,
            color="#111827",
            label="|F|",
        )
        axis_force_norm.set_xlabel("Time (s)")
        axis_force_norm.set_ylabel("Total Force (N)")
        axis_force_norm.grid(True, alpha=0.3)
        if plot_index == 0:
            axis_force_norm.legend(loc="best", fontsize=8)
        for local_index, switch_time, _ in local_switches:
            axis_force_norm.axvline(
                switch_time,
                color="0.25",
                linestyle=":",
                linewidth=0.8,
                alpha=0.75,
            )
            axis_force_norm.scatter(
                [switch_time],
                [force_norm_window[local_index]],
                color="#dc2626",
                s=16,
                zorder=3,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def send_urscript(robot_ip, robot_port, script_path):
    script = Path(script_path).read_bytes()
    if not script.endswith(b"\n"):
        script += b"\n"
    with socket.create_connection((robot_ip, robot_port), timeout=5.0) as sock:
        sock.sendall(script)
        sock.shutdown(socket.SHUT_WR)
        time.sleep(0.2)


def delayed_send(args):
    time.sleep(args.send_delay)
    print(
        f"Sending {args.script} to UR7e at {args.robot_ip}:{args.robot_port} ...",
        flush=True,
    )
    send_urscript(args.robot_ip, args.robot_port, args.script)
    print("URScript sent. Waiting for UR7e to connect back...", flush=True)


def send_command(conn, command_delta):
    if not np.all(np.isfinite(command_delta)):
        raise RuntimeError("COMMAND_NONFINITE")

    conn.sendall(
        f"({command_delta[0]:.9f},{command_delta[1]:.9f},{command_delta[2]:.9f})\n".encode(
            "utf-8"
        )
    )


def send_stop_command(conn):
    try:
        conn.sendall(b"(9999.0,0.0,0.0)\n")
    except OSError:
        pass


def wait_for_robot_return_to_initial(conn, buffer, timeout_s=20.0):
    deadline = time.monotonic() + timeout_s
    try:
        previous_timeout = conn.gettimeout()
        conn.settimeout(0.5)
    except OSError:
        print("UR7e connection is already closed; cannot wait for return confirmation.")
        return buffer, False
    try:
        while time.monotonic() < deadline:
            try:
                chunk = conn.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                print("UR7e connection closed while waiting for return confirmation.")
                return buffer, False

            if not chunk:
                print("UR7e disconnected before return confirmation.")
                return buffer, False

            buffer += chunk
            while b"\n" in buffer:
                raw_line, buffer = buffer.split(b"\n", 1)
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue

                message_type, payload = parse_robot_line(line)
                if message_type == "status":
                    print(f"UR7e STATUS: {','.join(payload)}")
                    if payload and payload[0] == "RETURNED_TO_INITIAL":
                        return buffer, True
                elif message_type == "error":
                    print(f"UR7e ERROR: {format_robot_error(payload)}")
        return buffer, False
    finally:
        try:
            conn.settimeout(previous_timeout)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="Run rolling intent-diffusion policy following on UR7e."
    )
    parser.add_argument("--robot-ip", default="192.168.56.101", help="UR7e IP address")
    parser.add_argument("--robot-port", type=int, default=30002)
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=50003)
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT))
    parser.add_argument("--send-delay", type=float, default=0.5)
    parser.add_argument("--accept-timeout", type=float, default=15.0)
    parser.add_argument(
        "--log-dir",
        default=str(WORKSPACE_ROOT / "logs" / "policy_following"),
    )
    parser.add_argument(
        "--config",
        default=str(MODEL_ROOT / "configs" / "default.yaml"),
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--sample-period-ms", type=float, default=2.0)
    parser.add_argument("--policy-sample-stride", type=int, default=5)
    parser.add_argument("--track-points", type=int, default=50)
    parser.add_argument("--overlap-ms", type=float, default=50.0)
    parser.add_argument("--max-policy-linear-speed", type=float, default=0.8)
    parser.add_argument("--max-command-displacement", type=float, default=0.8)
    parser.add_argument("--force-epsilon", type=float, default=1e-6)
    parser.add_argument("--plot-window-s", type=float, default=0.2)
    parser.add_argument("--plot-count", type=int, default=6)
    parser.add_argument("--plot-seed", type=int, default=None)
    parser.add_argument("--delta-x-window-s", type=float, default=1.0)
    parser.add_argument("--warmup-repeats", type=int, default=8)
    parser.add_argument("--compile-model", action="store_true")
    args = parser.parse_args()

    policy = IntentDiffusionPolicy(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device_name=args.device,
        compile_model=args.compile_model,
    )
    hist_len = int(policy.cfg["data"]["hist_len"])
    pred_len = int(policy.cfg["data"]["pred_len"])
    force_dim = int(policy.cfg["data"]["force_dim"])
    traj_dim = int(policy.cfg["data"]["traj_dim"])
    worker = AsyncInferenceWorker(
        policy=policy,
        hist_len=hist_len,
        force_dim=force_dim,
        traj_dim=traj_dim,
        warmup_repeats=args.warmup_repeats,
    )
    print(f"Warming up persistent inference worker ({args.warmup_repeats} repeats)...")
    worker.wait_until_ready()
    sample_period_s = args.sample_period_ms / 1000.0
    model_sample_period_s = sample_period_s * args.policy_sample_stride
    overlap_points = int(round((args.overlap_ms / 1000.0) / model_sample_period_s))
    overlap_points = max(0, min(overlap_points, max(0, args.track_points - 1)))
    tracker = RollingTracker(
        sample_period_s=model_sample_period_s,
        hist_len=hist_len,
        track_points_per_plan=args.track_points,
        overlap_points=overlap_points,
        max_policy_linear_speed=args.max_policy_linear_speed,
        max_command_displacement=args.max_command_displacement,
        force_epsilon=args.force_epsilon,
    )

    print(f"Policy checkpoint: {policy.checkpoint_path}")
    print(f"Checkpoint epoch: {policy.epoch}")
    print(f"DDIM steps: {policy.ddim_steps}, eta: {policy.eta}")
    print(
        f"Control period: {sample_period_s * 1000.0:.3f} ms, "
        f"policy sample period: {model_sample_period_s * 1000.0:.3f} ms"
    )
    print(
        "Two-layer execution: "
        f"policy block {args.track_points * model_sample_period_s * 1000.0:.1f} ms "
        f"({1.0 / (args.track_points * model_sample_period_s):.1f} Hz), "
        f"overlap {overlap_points * model_sample_period_s * 1000.0:.1f} ms, "
        f"launch interval "
        f"{(args.track_points - overlap_points) * model_sample_period_s * 1000.0:.1f} ms, "
        f"servoj command {sample_period_s * 1000.0:.1f} ms "
        f"({1.0 / sample_period_s:.1f} Hz)"
    )
    print(f"History: {hist_len} policy samples, prediction: {pred_len} policy samples")

    session_stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(args.log_dir) / f"ur7e_policy_session_{session_stamp}"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = create_log_file(log_dir)
    prediction_path = create_prediction_file(log_dir)
    rejected_prediction_path = create_rejected_prediction_file(log_dir)
    comparison_plot_path = log_dir / "inference_200ms_tracking_comparison.png"
    jump_summary_path = log_dir / "policy_switch_target_jumps.txt"
    interaction_plot_path = log_dir / "interaction_trajectory.png"
    delta_x_windows_plot_path = log_dir / "force_active_1s_delta_x_windows.png"
    initial_state_path = create_initial_state_file(log_dir)
    sender = threading.Thread(target=delayed_send, args=(args,), daemon=True)

    force_history = deque(maxlen=hist_len)
    tracked_position_history = deque(maxlen=hist_len)
    active_force_count = 0
    initial_tcp_xyz = None
    log_start = time.monotonic()
    tick = 0
    policy_tick = 0
    next_plan_id = 0
    pending_prediction = None
    last_inference_elapsed_ms = math.nan
    last_sample_elapsed_time = 0.0
    sent_command_delta = np.zeros(3, dtype=np.float32)
    interpolation_start_delta = np.zeros(3, dtype=np.float32)
    interpolation_target_delta = np.zeros(3, dtype=np.float32)
    switch_target_jump_m = math.nan
    interpolation_step = args.policy_sample_stride
    buffer = b""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.listen_host, args.listen_port))
        server.listen(1)
        server.settimeout(args.accept_timeout)

        print(f"Listening on {args.listen_host}:{args.listen_port}")
        print(f"Saving data to {log_path}")
        print(f"Saving full policy predictions to {prediction_path}")
        sender.start()

        try:
            conn, peer = server.accept()
        except socket.timeout:
            print("Timed out waiting for UR7e to connect back.")
            return

        try:
            if conn is not None:
                print(f"UR7e connected from {peer[0]}:{peer[1]}")
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        print("UR7e disconnected.")
                        return

                    buffer += chunk
                    while b"\n" in buffer:
                        raw_line, buffer = buffer.split(b"\n", 1)
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue

                        message_type, payload = parse_robot_line(line)
                        if message_type == "error":
                            print(f"UR7e ERROR: {format_robot_error(payload)}")
                            buffer, returned = wait_for_robot_return_to_initial(
                                conn,
                                buffer,
                            )
                            if not returned:
                                print(
                                    "Timed out waiting for UR7e to confirm "
                                    "initial pose return."
                                )
                            return
                        if message_type == "status":
                            print(f"UR7e STATUS: {','.join(payload)}")
                            continue
                        if message_type == "init":
                            joint_angles, tcp_pose, _, _ = payload
                            initial_tcp_xyz = np.asarray(tcp_pose[:3], dtype=np.float32)
                            save_initial_state(
                                initial_state_path,
                                joint_angles,
                                tcp_pose,
                            )
                            log_start = time.monotonic()
                            tick = 0
                            policy_tick = 0
                            sent_command_delta = np.zeros(3, dtype=np.float32)
                            interpolation_start_delta = np.zeros(3, dtype=np.float32)
                            interpolation_target_delta = np.zeros(3, dtype=np.float32)
                            switch_target_jump_m = math.nan
                            interpolation_step = args.policy_sample_stride
                            print(f"Saved initial state to {initial_state_path}")
                            continue

                        if initial_tcp_xyz is None:
                            continue

                        joint_angles, tcp_pose, wrench, offset, control_force = payload
                        sample = RobotSample(
                            joint_angles=joint_angles,
                            tcp_pose=tcp_pose,
                            calibrated_wrench=wrench,
                            wrench_offset=offset,
                            control_force=control_force,
                            elapsed_time=time.monotonic() - log_start,
                            tick=tick,
                        )
                        last_sample_elapsed_time = sample.elapsed_time
                        tick += 1

                        force_np = np.asarray(control_force, dtype=np.float32)
                        position_np = np.asarray(tcp_pose[:3], dtype=np.float32)
                        policy_input_position_np = position_np.astype(np.float32)
                        policy_sample_ready = (
                            sample.tick % args.policy_sample_stride == 0
                        )

                        if policy_sample_ready:
                            current_policy_tick = policy_tick
                            force_history.append(force_np)
                            tracked_position_history.append(policy_input_position_np)

                            active = tracker.force_is_active(force_np)
                            if active:
                                active_force_count += 1
                            else:
                                active_force_count = 0
                        else:
                            current_policy_tick = policy_tick

                        history_ready = (
                            len(force_history) == hist_len
                            and len(tracked_position_history) == hist_len
                        )
                        stable_active = active_force_count >= hist_len

                        result = worker.pop()
                        if result is not None:
                            if stable_active:
                                pending_prediction = result
                            else:
                                pending_prediction = None

                        if not stable_active:
                            pending_prediction = None
                            command_abs = position_np
                            command_delta = command_abs - initial_tcp_xyz
                            command_delta = tracker.hold_position(
                                command_delta,
                                command_abs,
                            )
                            sent_command_delta = command_delta.astype(np.float32)
                            interpolation_start_delta = sent_command_delta.copy()
                            interpolation_target_delta = sent_command_delta.copy()
                            policy_target_abs = command_abs
                            switch_target_jump_m = math.nan
                            interpolation_step = args.policy_sample_stride
                        else:
                            if policy_sample_ready:
                                if pending_prediction is not None:
                                    last_inference_elapsed_ms = (
                                        pending_prediction.elapsed_ms
                                    )
                                    offset_index = tracker.load_prediction(
                                        pending_prediction,
                                        current_policy_tick,
                                        initial_tcp_xyz + sent_command_delta,
                                    )
                                    append_prediction(
                                        prediction_path,
                                        pending_prediction,
                                        model_sample_period_s,
                                    )
                                    print(
                                        "Inference ready: "
                                        f"{pending_prediction.elapsed_ms:.2f} ms, "
                                        "loaded at policy boundary, "
                                        f"tracking from future index {offset_index}",
                                        flush=True,
                                    )
                                    pending_prediction = None

                                previous_plan_id = tracker.last_plan_id
                                if tracker.should_launch_next(
                                    active=stable_active,
                                    history_ready=history_ready,
                                    worker_ready=worker.can_launch(),
                                ):
                                    worker.launch(
                                        next_plan_id,
                                        current_policy_tick,
                                        np.asarray(force_history, dtype=np.float32),
                                        np.asarray(
                                            tracked_position_history,
                                            dtype=np.float32,
                                        ),
                                    )
                                    next_plan_id += 1

                                interpolation_start_delta = sent_command_delta.copy()
                                interpolation_target_delta = tracker.next_command(
                                    initial_tcp_xyz
                                )
                                if (
                                    tracker.last_plan_id >= 0
                                    and tracker.last_plan_id != previous_plan_id
                                ):
                                    switch_target_jump_m = float(
                                        np.linalg.norm(
                                            interpolation_target_delta
                                            - interpolation_start_delta
                                        )
                                    )
                                else:
                                    switch_target_jump_m = math.nan
                                interpolation_step = 0

                            if interpolation_step < args.policy_sample_stride:
                                interpolation_step += 1
                                alpha = interpolation_step / args.policy_sample_stride
                                command_delta = (
                                    interpolation_start_delta
                                    + (
                                        interpolation_target_delta
                                        - interpolation_start_delta
                                    )
                                    * alpha
                                ).astype(np.float32)
                            else:
                                command_delta = interpolation_target_delta

                            sent_command_delta = command_delta.astype(np.float32)
                            command_abs = initial_tcp_xyz + sent_command_delta
                            policy_target_abs = (
                                initial_tcp_xyz + interpolation_target_delta
                            )

                        if policy_sample_ready:
                            policy_tick += 1

                        send_command(conn, command_delta)
                        append_log(
                            log_path,
                            sample,
                            command_delta,
                            command_abs,
                            policy_target_abs,
                            switch_target_jump_m,
                            tracker.last_plan_id,
                            tracker.last_prediction_index,
                            last_inference_elapsed_ms,
                        )
                        switch_target_jump_m = math.nan
        except Exception as exc:
            print(f"Safety stop: {exc}")
            append_rejected_prediction(
                rejected_prediction_path,
                tracker,
                last_sample_elapsed_time,
                exc,
                model_sample_period_s,
            )
            send_stop_command(conn)
            buffer, returned = wait_for_robot_return_to_initial(conn, buffer)
            if not returned:
                print("Timed out waiting for UR7e to confirm initial pose return.")
        except KeyboardInterrupt:
            print("\nStopped. Requesting UR7e return to initial pose...")
            send_stop_command(conn)
            buffer, returned = wait_for_robot_return_to_initial(conn, buffer)
            if not returned:
                print("Timed out waiting for UR7e to confirm initial pose return.")
        finally:
            worker.stop()
            try:
                conn.close()
            except OSError:
                pass
            print(f"Saved data to {log_path}")
            print(f"Saved full policy predictions to {prediction_path}")
            print(f"Saved rejected policy predictions to {rejected_prediction_path}")
            plot_path, jump_summary = plot_inference_tracking_windows(
                log_path,
                comparison_plot_path,
                jump_summary_path,
                count=args.plot_count,
                window_s=args.plot_window_s,
                seed=args.plot_seed,
            )
            if plot_path is not None:
                print(f"Saved inference tracking comparison plot to {plot_path}")
            if jump_summary is not None:
                print(f"Saved policy switch target jumps to {jump_summary_path}")
                print(
                    "Policy switch target jump: "
                    f"count={jump_summary['count']}, "
                    f"mean={jump_summary['mean_mm']:.2f} mm, "
                    f"p95={jump_summary['p95_mm']:.2f} mm, "
                    f"max={jump_summary['max_mm']:.2f} mm"
                )
            interaction_path = plot_interaction_trajectory(
                log_path,
                prediction_path,
                rejected_prediction_path,
                interaction_plot_path,
            )
            if interaction_path is not None:
                print(f"Saved interaction trajectory plot to {interaction_path}")
            delta_x_path = plot_force_active_delta_x_windows(
                log_path,
                delta_x_windows_plot_path,
                count=args.plot_count,
                window_s=args.delta_x_window_s,
                seed=args.plot_seed,
                force_epsilon=args.force_epsilon,
            )
            if delta_x_path is not None:
                print(f"Saved force-active delta-x windows plot to {delta_x_path}")


if __name__ == "__main__":
    main()
