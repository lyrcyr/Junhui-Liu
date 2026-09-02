import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from robot_goal_diffusion_module3.src.models.build import build_model  # noqa: E402
from robot_goal_diffusion_module3.src.utils.checkpoint import load_checkpoint  # noqa: E402
from robot_goal_diffusion_module3.src.utils.config import load_yaml  # noqa: E402
from robot_goal_diffusion_module3.src.utils.normalization import (  # noqa: E402
    denormalize_action,
    normalize_sample,
)


def checkpoint_epoch(path):
    stem = Path(path).stem
    if not stem.startswith("epoch_"):
        return -1
    try:
        return int(stem[len("epoch_"):])
    except ValueError:
        return -1


def latest_module3_checkpoint(directory):
    directory = Path(directory)
    best = directory / "best.pt"
    if best.exists():
        return best
    latest = directory / "last.pt"
    if latest.exists():
        return latest
    candidates = sorted(directory.glob("epoch_*.pt"), key=checkpoint_epoch)
    return candidates[-1] if candidates else None


@dataclass
class Module3Task:
    plan_id: int
    generation_id: int
    snapshot_timestamp: float
    snapshot_tcp: np.ndarray
    tcp_history: np.ndarray
    locked_goal_position: np.ndarray


@dataclass
class Module3Result:
    plan_id: int
    generation_id: int
    inference_start_timestamp: float
    inference_end_timestamp: float
    inference_latency_ms: float
    snapshot_timestamp: float
    snapshot_tcp: np.ndarray
    pred_future_delta: np.ndarray
    pred_absolute: np.ndarray


class Module3Policy:
    """Online adapter for trained Module 3 without changing model code."""

    def __init__(self, cfg, workspace_root=WORKSPACE_ROOT):
        self.cfg = cfg
        self.workspace_root = Path(workspace_root)
        self.config_path = self._resolve(cfg["config"])
        self.model_cfg = load_yaml(self.config_path)
        self.module_root = self.config_path.parent.parent
        self.device = cfg.get("device", self.model_cfg.get("training", {}).get("device", "cuda"))
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        self.device = torch.device(self.device)
        self.model = build_model(self.model_cfg).to(self.device)
        self.checkpoint_path = self._checkpoint()
        checkpoint = load_checkpoint(self.checkpoint_path, self.model, device=self.device)
        self.normalization = checkpoint["normalization"]
        self.epoch = checkpoint.get("epoch", "unknown")
        self.hist_len = int(self.model_cfg["data"]["hist_len"])
        self.pred_len = int(self.model_cfg["data"]["pred_len"])
        self.traj_dim = int(self.model_cfg["data"].get("traj_dim", 3))
        self.sample_period_s = 1.0 / float(self.model_cfg["data"].get("sample_rate", 100.0))
        self.ddim_steps = int(self.model_cfg.get("inference", {}).get("ddim_steps", 1))
        self.eta = float(self.model_cfg.get("inference", {}).get("eta", 0.0))
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def _resolve(self, path):
        path = Path(path)
        return path if path.is_absolute() else self.workspace_root / path

    def _checkpoint(self):
        checkpoint = self.cfg.get("checkpoint")
        if checkpoint:
            return self._resolve(checkpoint)
        checkpoints_dir = self.module_root / self.model_cfg["paths"]["checkpoints"]
        latest = latest_module3_checkpoint(checkpoints_dir)
        if latest is None:
            raise FileNotFoundError(f"No Module 3 checkpoint found in {checkpoints_dir}")
        return latest

    def predict(self, task):
        tcp_history = np.asarray(task.tcp_history, dtype=np.float32)
        if len(tcp_history) < self.hist_len + 1:
            raise ValueError("Module 3 online input needs hist_len + 1 TCP positions.")
        tcp_window = tcp_history[-(self.hist_len + 1):]
        hist_positions = tcp_window[1:]
        prev_positions = tcp_window[:-1]
        robot_delta_history = hist_positions - prev_positions
        goal_relative_history = np.asarray(task.locked_goal_position, dtype=np.float32)[None, :] - hist_positions
        raw = {
            "robot_delta_history": robot_delta_history,
            "goal_relative_history": goal_relative_history,
            "future_robot_delta": np.zeros((self.pred_len, self.traj_dim), dtype=np.float32),
        }
        normalized = normalize_sample(raw, self.normalization)
        condition_input = np.concatenate(
            [normalized["robot_delta_history"], normalized["goal_relative_history"]],
            axis=-1,
        )
        condition = torch.as_tensor(condition_input[None, :, :], dtype=torch.float32, device=self.device)
        start = time.monotonic()
        with torch.inference_mode():
            global_cond = self.model.condition_encoder(condition)
            sample = self.model.diffusion.ddim_sample(
                global_cond,
                horizon=self.pred_len,
                traj_dim=self.traj_dim,
                steps=self.ddim_steps,
                eta=self.eta,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        end = time.monotonic()
        pred_delta = denormalize_action(sample[0], self.normalization).detach().cpu().numpy().astype(np.float32)
        pred_abs = np.asarray(task.snapshot_tcp, dtype=np.float32)[None, :] + np.cumsum(pred_delta, axis=0)
        return Module3Result(
            plan_id=task.plan_id,
            generation_id=task.generation_id,
            inference_start_timestamp=start,
            inference_end_timestamp=end,
            inference_latency_ms=(end - start) * 1000.0,
            snapshot_timestamp=float(task.snapshot_timestamp),
            snapshot_tcp=np.asarray(task.snapshot_tcp, dtype=np.float32),
            pred_future_delta=pred_delta,
            pred_absolute=pred_abs.astype(np.float32),
        )


class AsyncModule3Worker:
    def __init__(self, policy):
        self.policy = policy
        self.condition = threading.Condition()
        self.pending = False
        self.task = None
        self.result = None
        self.error = None
        self.stop_requested = False
        self.thread = threading.Thread(target=self._loop, name="module3-worker", daemon=True)
        self.thread.start()

    def can_launch(self):
        with self.condition:
            return not self.pending and self.task is None

    def launch(self, task):
        with self.condition:
            if self.pending or self.task is not None:
                return False
            self.pending = True
            self.task = task
            self.condition.notify()
            return True

    def cancel(self):
        with self.condition:
            self.task = None
            self.result = None
            self.pending = False

    def pop(self):
        with self.condition:
            if self.error is not None:
                error = self.error
                self.error = None
                raise error
            result = self.result
            self.result = None
            return result

    def stop(self):
        with self.condition:
            self.stop_requested = True
            self.condition.notify_all()
        self.thread.join(timeout=1.0)
        if self.thread.is_alive():
            print("Module 3 worker did not stop within 1.0s; continuing shutdown.", flush=True)

    def _loop(self):
        while True:
            with self.condition:
                while self.task is None and not self.stop_requested:
                    self.condition.wait()
                if self.stop_requested:
                    return
                task = self.task
                self.task = None
            try:
                result = self.policy.predict(task)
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


class ActivePlan:
    """Latency-compensated, re-anchored 100 Hz Module 3 plan."""

    def __init__(self, sample_period_s, overlap_ms, max_linear_speed, max_displacement):
        self.sample_period_s = float(sample_period_s)
        self.overlap_steps = max(0, int(round(float(overlap_ms) / 1000.0 / self.sample_period_s)))
        self.max_linear_speed = float(max_linear_speed)
        self.max_displacement = float(max_displacement)
        self.plan_id = -1
        self.positions = None
        self.cursor = 0.0
        self.last_robot_target = None
        self.last_delta = np.zeros(3, dtype=np.float32)
        self.last_age_steps = 0
        self.last_age_ms = 0.0
        self.last_speed_diagnostics = None
        self.last_interpolation_diagnostics = None

    def clear(self):
        self.plan_id = -1
        self.positions = None
        self.cursor = 0.0
        self.last_robot_target = None
        self.last_delta = np.zeros(3, dtype=np.float32)
        self.last_speed_diagnostics = None
        self.last_interpolation_diagnostics = None

    def has_plan(self):
        return self.positions is not None and self.cursor < max(0, len(self.positions) - 1)

    def remaining_steps(self):
        if self.positions is None:
            return 0
        return max(0, int(math.ceil((len(self.positions) - 1) - self.cursor)))

    def _position_at_cursor(self, cursor):
        if self.positions is None:
            return None
        cursor = max(0.0, min(float(cursor), float(len(self.positions) - 1)))
        lo = int(math.floor(cursor))
        hi = min(lo + 1, len(self.positions) - 1)
        q = float(cursor - lo)
        return ((1.0 - q) * self.positions[lo] + q * self.positions[hi]).astype(np.float32)

    def future_positions(self, steps):
        if not self.has_plan() or steps <= 0:
            return np.zeros((0, 3), dtype=np.float32)
        refs = []
        for step in range(int(steps)):
            cursor = min(self.cursor + float(step + 1), float(len(self.positions) - 1))
            position = self._position_at_cursor(cursor)
            if position is not None:
                refs.append(position)
        return np.asarray(refs, dtype=np.float32)

    def reanchor(self, anchor_abs):
        if self.positions is None:
            return
        anchor_abs = np.asarray(anchor_abs, dtype=np.float32).reshape(3)
        if not np.all(np.isfinite(anchor_abs)):
            raise RuntimeError("MODULE3_REANCHOR_NONFINITE")
        current_ref = self._position_at_cursor(self.cursor)
        if current_ref is None:
            return
        offset = anchor_abs - current_ref
        self.positions = (self.positions + offset[None, :]).astype(np.float32)
        self.last_robot_target = anchor_abs.copy()

    def load(self, result, now_timestamp, expected_anchor_abs):
        latency_s = max(0.0, float(result.inference_end_timestamp) - float(result.snapshot_timestamp))
        age_steps = int(math.ceil(latency_s / self.sample_period_s))
        self.last_age_steps = age_steps
        self.last_age_ms = latency_s * 1000.0
        pred_delta = np.asarray(result.pred_future_delta, dtype=np.float32)
        if age_steps >= len(pred_delta):
            raise RuntimeError("MODULE3_PLAN_TOO_OLD")
        expected_anchor_abs = np.asarray(expected_anchor_abs, dtype=np.float32).reshape(3)
        if not np.all(np.isfinite(expected_anchor_abs)):
            raise RuntimeError("MODULE3_EXPECTED_ANCHOR_NONFINITE")

        new_deltas = pred_delta[age_steps:]
        new_positions = np.vstack([
            expected_anchor_abs,
            expected_anchor_abs[None, :] + np.cumsum(new_deltas, axis=0),
        ]).astype(np.float32)
        old_positions = self.future_positions(self.overlap_steps)
        blend_steps = min(self.overlap_steps, len(old_positions), max(0, len(new_positions) - 1))
        if blend_steps > 0:
            for j in range(blend_steps):
                alpha = float(j + 1) / float(blend_steps)
                new_positions[j + 1] = old_positions[j] * (1.0 - alpha) + new_positions[j + 1] * alpha
        self._validate_delta(np.diff(new_positions, axis=0).astype(np.float32))
        self.plan_id = int(result.plan_id)
        self.positions = new_positions.astype(np.float32)
        self.cursor = 0.0
        self.last_robot_target = self.positions[0].copy()
        return age_steps

    def _validate_delta(self, deltas):
        if not np.all(np.isfinite(deltas)):
            raise RuntimeError("MODULE3_DELTA_NONFINITE")
        speeds = np.linalg.norm(deltas, axis=1) / self.sample_period_s
        if len(speeds) and float(np.max(speeds)) > self.max_linear_speed:
            max_index = int(np.argmax(speeds))
            self.last_speed_diagnostics = {
                "source": "module3_raw_plan",
                "robot_policy_speed_m_s": float(speeds[max_index]),
                "robot_policy_delta_norm_m": float(np.linalg.norm(deltas[max_index])),
                "limit_m_s": self.max_linear_speed,
                "sample_period_s": self.sample_period_s,
                "plan_step": max_index,
            }
            raise RuntimeError(
                f"MODULE3_RAW_SPEED_LIMIT,{float(np.max(speeds)):.9f},LIMIT,{self.max_linear_speed:.9f}"
            )

    def step_delta(self, previous_command_abs, dt_s=None):
        if not self.has_plan():
            self.last_delta = np.zeros(3, dtype=np.float32)
            return self.last_delta
        dt_s = self.sample_period_s if dt_s is None else max(float(dt_s), 1.0e-4)
        next_cursor = min(
            self.cursor + dt_s / self.sample_period_s,
            float(len(self.positions) - 1),
        )
        lo = int(math.floor(next_cursor))
        hi = min(lo + 1, len(self.positions) - 1)
        q = float(next_cursor - lo)
        target = (1.0 - q) * self.positions[lo] + q * self.positions[hi]
        delta = target - np.asarray(previous_command_abs, dtype=np.float32)
        if not np.all(np.isfinite(delta)):
            raise RuntimeError("MODULE3_COMMAND_DELTA_NONFINITE")
        speed = float(np.linalg.norm(delta) / dt_s)
        if speed > self.max_linear_speed:
            self.last_speed_diagnostics = {
                "source": "module3_command_step",
                "robot_policy_speed_m_s": speed,
                "robot_policy_delta_norm_m": float(np.linalg.norm(delta)),
                "limit_m_s": self.max_linear_speed,
                "sample_period_s": self.sample_period_s,
                "command_dt_s": dt_s,
                "plan_cursor": self.cursor,
                "next_plan_cursor": next_cursor,
            }
            raise RuntimeError(f"SHARED_COMMAND_SPEED_LIMIT,{speed:.9f},LIMIT,{self.max_linear_speed:.9f}")
        if float(np.linalg.norm(target - self.positions[0])) > self.max_displacement:
            raise RuntimeError("SHARED_COMMAND_DISPLACEMENT_LIMIT")
        segment_delta = self.positions[hi] - self.positions[lo]
        self.last_interpolation_diagnostics = {
            "plan_cursor": self.cursor,
            "next_plan_cursor": next_cursor,
            "segment_index": lo,
            "segment_fraction": q,
            "source_segment_speed_m_s": float(np.linalg.norm(segment_delta) / self.sample_period_s),
            "interpolation_dt_s": dt_s,
        }
        self.cursor = next_cursor
        self.last_delta = delta.astype(np.float32)
        self.last_robot_target = target.astype(np.float32)
        return self.last_delta

    def future_deltas(self, steps):
        if not self.has_plan() or steps <= 0:
            return np.zeros((0, 3), dtype=np.float32)
        start = max(int(math.floor(self.cursor)), 0)
        positions = self.positions[start:min(len(self.positions), start + int(steps) + 2)]
        if len(positions) < 2:
            return np.zeros((0, 3), dtype=np.float32)
        return np.diff(positions, axis=0).astype(np.float32)[: int(steps)]
