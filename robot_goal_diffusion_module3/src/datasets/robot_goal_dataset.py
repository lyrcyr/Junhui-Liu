from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import csv
import glob
import json

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class RawRobotGoalDemo:
    demo_id: str
    tcp: np.ndarray
    goal_position: np.ndarray
    goal_id: Any
    timestamps: Optional[np.ndarray] = None


def parse_time_s(value: str) -> float:
    if ":" not in value:
        return float(value)
    seconds, millis = value.split(":", 1)
    return float(seconds) + float(millis) / 1000.0


def unique_monotonic(time_s: np.ndarray, array: np.ndarray):
    order = np.argsort(time_s, kind="stable")
    sorted_time = time_s[order]
    keep_sorted = np.concatenate(([True], np.diff(sorted_time) > 0.0))
    keep_order = order[keep_sorted]
    return time_s[keep_order], array[keep_order]


def resample_array(time_s: np.ndarray, array: np.ndarray, target_time: np.ndarray):
    return np.stack(
        [np.interp(target_time, time_s, array[:, axis]) for axis in range(array.shape[1])],
        axis=1,
    )


def make_target_time(time_s: np.ndarray, sample_rate_hz: float):
    dt = 1.0 / float(sample_rate_hz)
    return np.arange(time_s[0], time_s[-1] + dt * 0.5, dt, dtype=np.float64)


def load_goal_definition(goal_file: str):
    with open(goal_file, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    goal_items = payload["goals"] if isinstance(payload, dict) else payload
    goals_by_source = {}
    for index, item in enumerate(goal_items):
        goal_id = str(item.get("goal_id", item.get("id", index)))
        source_dir = str(item.get("source_dir", goal_id))
        position = item.get("position_xyz_m", item.get("xyz", item.get("position")))
        goals_by_source[source_dir] = {
            "goal_id": goal_id,
            "position": np.asarray(position, dtype=np.float32),
        }
    return goals_by_source


class RobotGoalDatasetAdapter:
    """Loads complete Module 2 raw admittance demonstrations for Module 3.

    The adapter reads segment-level trajectories and ground-truth task goals.
    It never reads Module 2 window/cache files and never calls Module 2 models.
    """

    def __init__(self, cfg: Dict[str, Any], module_root: Optional[Path] = None):
        self.cfg = cfg
        self.module_root = Path(module_root or Path(__file__).resolve().parents[2])

    def resolve_path(self, path: Optional[str]) -> Optional[Path]:
        if path is None:
            return None
        p = Path(path)
        if p.is_absolute():
            return p
        return (self.module_root / p).resolve()

    def _all_segment_paths(self) -> List[str]:
        data_cfg = self.cfg["data"]
        raw_root = self.resolve_path(data_cfg.get("raw_root"))
        if raw_root is None:
            return []
        pattern = data_cfg.get("log_pattern", "target_*/segment_*.txt")
        return sorted(glob.glob(str(raw_root / pattern)))

    def _split_paths(self, paths: Sequence[str], split: str) -> List[str]:
        manifest = self.resolve_path(self.cfg["data"].get(f"{split}_manifest"))
        if manifest:
            with open(manifest, "r", encoding="utf-8") as handle:
                return [line.strip() for line in handle if line.strip()]

        ratios = self.cfg["data"].get(
            "split_ratios", {"train": 0.7, "val": 0.15, "test": 0.15}
        )
        train_ratio = float(ratios.get("train", 0.7))
        val_ratio = float(ratios.get("val", 0.15))
        by_target: Dict[str, List[str]] = {}
        for path in paths:
            by_target.setdefault(Path(path).parent.name, []).append(path)

        selected = []
        for _target_id, target_paths in sorted(by_target.items()):
            target_paths = sorted(target_paths)
            count = len(target_paths)
            train_end = max(1, int(round(count * train_ratio)))
            val_end = max(train_end + 1, int(round(count * (train_ratio + val_ratio))))
            train_end = min(train_end, count)
            val_end = min(val_end, count)
            if split == "train":
                selected.extend(target_paths[:train_end])
            elif split == "val":
                selected.extend(target_paths[train_end:val_end])
            elif split == "test":
                selected.extend(target_paths[val_end:])
            else:
                raise ValueError(f"Unknown split: {split}")
        return selected

    def _load_segment_tcp(self, path: str):
        data_cfg = self.cfg["data"]
        time_column = data_cfg.get("time_column", "time_s_ms")
        tcp_columns = data_cfg.get("tcp_columns", ["tcp_x_m", "tcp_y_m", "tcp_z_m"])
        with open(path, "r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"{path} is empty")
        missing = [name for name in [time_column] + list(tcp_columns) if name not in rows[0]]
        if missing:
            raise KeyError(f"{path} missing required columns: {missing}")
        time_s = np.asarray([parse_time_s(row[time_column]) for row in rows], dtype=np.float64)
        tcp = np.asarray([[row[name] for name in tcp_columns] for row in rows], dtype=np.float64)
        return unique_monotonic(time_s, tcp)

    def load_demonstrations(self, split: str) -> List[RawRobotGoalDemo]:
        goal_file = self.resolve_path(self.cfg["data"].get("goal_file"))
        if goal_file is None or not goal_file.exists():
            raise FileNotFoundError(f"Goal definition file not found: {goal_file}")
        goals_by_source = load_goal_definition(str(goal_file))
        paths = self._split_paths(self._all_segment_paths(), split)
        max_demos = self.cfg["data"].get("max_demos_per_split")
        if max_demos is not None:
            paths = paths[: int(max_demos)]

        sample_rate = float(self.cfg["data"].get("sample_rate", 100.0))
        min_positions = int(self.cfg["data"]["hist_len"]) + 1
        demos = []
        for path in paths:
            source_dir = Path(path).parent.name
            if source_dir not in goals_by_source:
                raise KeyError(f"No goal definition for source directory {source_dir}")
            time_s, tcp = self._load_segment_tcp(path)
            target_time = make_target_time(time_s, sample_rate)
            if len(target_time) < min_positions:
                continue
            tcp_resampled = resample_array(time_s, tcp, target_time).astype(np.float32)
            demos.append(
                RawRobotGoalDemo(
                    demo_id=str(path),
                    tcp=tcp_resampled,
                    goal_position=goals_by_source[source_dir]["position"],
                    goal_id=goals_by_source[source_dir]["goal_id"],
                    timestamps=target_time.astype(np.float32),
                )
            )

        if not demos and self.cfg["data"].get("allow_synthetic_if_missing"):
            return make_synthetic_demos(split)
        return demos


def build_robot_goal_sample(
    tcp: np.ndarray,
    goal_position: np.ndarray,
    current_index: int,
    hist_len: int,
    pred_len: int,
):
    tcp = np.asarray(tcp, dtype=np.float32)
    goal_position = np.asarray(goal_position, dtype=np.float32)
    t = int(current_index)
    h = int(hist_len)
    pred_len = int(pred_len)
    if t < h:
        raise ValueError("current_index must be at least hist_len to obtain true history deltas")
    if tcp.ndim != 2 or tcp.shape[1] != 3:
        raise ValueError(f"tcp must have shape [N,3], got {tcp.shape}")

    hist_positions = tcp[t - h + 1 : t + 1]
    prev_hist_positions = tcp[t - h : t]
    robot_delta_history = hist_positions - prev_hist_positions
    goal_relative_history = goal_position[None, :] - hist_positions

    terminal = tcp[-1]
    future_positions = []
    for k in range(1, pred_len + 1):
        idx = t + k
        future_positions.append(tcp[idx] if idx < len(tcp) else terminal)
    future_positions = np.asarray(future_positions, dtype=np.float32)
    prev_future_positions = np.vstack([tcp[t : t + 1], future_positions[:-1]])
    future_robot_delta = future_positions - prev_future_positions
    return robot_delta_history, goal_relative_history, future_robot_delta


def build_condition_input(robot_delta_history, goal_relative_history):
    return torch.cat([robot_delta_history, goal_relative_history], dim=-1)


class RobotGoalDataset(Dataset):
    def __init__(
        self,
        demonstrations: Iterable[RawRobotGoalDemo],
        hist_len: int,
        pred_len: int,
        stride_steps: int = 10,
        normalization: Optional[Dict[str, Any]] = None,
        max_samples: Optional[int] = None,
    ):
        self.demonstrations = list(demonstrations)
        self.hist_len = int(hist_len)
        self.pred_len = int(pred_len)
        self.stride_steps = int(stride_steps)
        self.normalization = normalization
        self.samples = []
        self._index_samples()
        if max_samples is not None:
            self.samples = self.samples[: int(max_samples)]
        if not self.samples:
            raise RuntimeError("No valid Module 3 windows from complete demonstrations.")

    def _index_samples(self):
        for demo_index, demo in enumerate(self.demonstrations):
            tcp = np.asarray(demo.tcp, dtype=np.float32)
            if len(tcp) < self.hist_len + 1:
                continue
            for t in range(self.hist_len, len(tcp), self.stride_steps):
                self.samples.append((demo_index, t))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        demo_index, t = self.samples[index]
        demo = self.demonstrations[demo_index]
        robot_delta_history, goal_relative_history, future_robot_delta = build_robot_goal_sample(
            demo.tcp, demo.goal_position, t, self.hist_len, self.pred_len
        )
        current_tcp = np.asarray(demo.tcp[t], dtype=np.float32)
        raw = {
            "robot_delta_history": robot_delta_history,
            "goal_relative_history": goal_relative_history,
            "future_robot_delta": future_robot_delta,
        }
        if self.normalization is not None:
            from robot_goal_diffusion_module3.src.utils.normalization import normalize_sample

            raw = normalize_sample(raw, self.normalization)
        return {
            "robot_delta_history": torch.tensor(raw["robot_delta_history"], dtype=torch.float32),
            "goal_relative_history": torch.tensor(raw["goal_relative_history"], dtype=torch.float32),
            "condition_input": build_condition_input(
                torch.tensor(raw["robot_delta_history"], dtype=torch.float32),
                torch.tensor(raw["goal_relative_history"], dtype=torch.float32),
            ),
            "future_robot_delta": torch.tensor(raw["future_robot_delta"], dtype=torch.float32),
            "goal_id": str(demo.goal_id),
            "goal_position": torch.tensor(demo.goal_position, dtype=torch.float32),
            "demo_id": demo.demo_id,
            "current_index": torch.tensor(t, dtype=torch.long),
            "current_tcp": torch.tensor(current_tcp, dtype=torch.float32),
            "goal_distance": torch.tensor(
                np.linalg.norm(demo.goal_position - current_tcp), dtype=torch.float32
            ),
        }


def make_synthetic_demos(split: str):
    rng = np.random.default_rng({"train": 0, "val": 1, "test": 2}.get(split, 3))
    demos = []
    for demo_idx in range(3):
        start = rng.normal(0.0, 0.05, size=3).astype(np.float32)
        goal = np.asarray([0.35, -0.1 + 0.1 * demo_idx, 0.08], dtype=np.float32)
        alpha = np.linspace(0.0, 1.0, 140, dtype=np.float32)[:, None]
        tcp = start[None, :] * (1.0 - alpha) + goal[None, :] * alpha
        tcp += 0.003 * np.sin(np.linspace(0, 6, 140, dtype=np.float32))[:, None]
        demos.append(
            RawRobotGoalDemo(
                demo_id=f"synthetic_{split}_{demo_idx}",
                tcp=tcp.astype(np.float32),
                goal_position=goal,
                goal_id=f"synthetic_goal_{demo_idx}",
                timestamps=np.arange(len(tcp), dtype=np.float32) / 100.0,
            )
        )
    return demos

