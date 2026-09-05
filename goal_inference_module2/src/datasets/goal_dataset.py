from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

import csv
import glob
import json

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class RawGoalDemonstration:
    demo_id: Any
    # Module 2 uses the force that actually drives admittance:
    # [control_fx_N, control_fy_N, control_fz_N], not raw calibrated wrench.
    force: np.ndarray
    tcp: np.ndarray
    candidate_goals: np.ndarray
    target_goal_id: Any
    goal_ids: Optional[List[Any]] = None
    timestamps: Optional[np.ndarray] = None
    progress: Optional[np.ndarray] = None


class GoalDatasetAdapter:
    """Adapter boundary for future collected demonstrations.

    Real file names, fields, goal IDs, and coordinate sources belong here or in
    config. The neural network code only consumes relative candidate goals.

    For admittance demonstrations, ``RawGoalDemonstration.force`` must be the
    deadband/smoothband-filtered control force that was actually fed to the
    admittance dynamics: control_fx_N, control_fy_N, control_fz_N.
    """

    def __init__(self, cfg):
        self.cfg = cfg

    @staticmethod
    def parse_time_s(value):
        if ":" not in value:
            return float(value)
        seconds, millis = value.split(":", 1)
        return float(seconds) + float(millis) / 1000.0

    @staticmethod
    def unique_monotonic(time_s, *arrays):
        order = np.argsort(time_s, kind="stable")
        sorted_time = time_s[order]
        keep_sorted = np.concatenate(([True], np.diff(sorted_time) > 0.0))
        keep_order = order[keep_sorted]
        return (time_s[keep_order],) + tuple(array[keep_order] for array in arrays)

    @staticmethod
    def resample_array(time_s, array, target_time):
        columns = [
            np.interp(target_time, time_s, array[:, axis])
            for axis in range(array.shape[1])
        ]
        return np.stack(columns, axis=1)

    @staticmethod
    def make_target_time(time_s, sample_rate_hz):
        dt = 1.0 / float(sample_rate_hz)
        return np.arange(time_s[0], time_s[-1] + dt * 0.5, dt, dtype=np.float64)

    def _load_goal_definition(self):
        goal_definition = self.cfg.get("goal_definition", {})
        fixed_goals = goal_definition.get("fixed_goals")
        if fixed_goals:
            goal_ids = [
                str(item.get("goal_id", item.get("id", index)))
                for index, item in enumerate(fixed_goals)
            ]
            goals = np.asarray(
                [
                    item.get("position_xyz_m", item.get("xyz", item.get("position")))
                    for item in fixed_goals
                ],
                dtype=np.float32,
            )
            source_dirs = {
                str(item.get("source_dir", goal_id)): goal_id
                for item, goal_id in zip(fixed_goals, goal_ids)
            }
            return goal_ids, goals, source_dirs

        goal_file = goal_definition.get("goal_file")
        if not goal_file:
            raise ValueError("goal_definition.goal_file or fixed_goals must be set.")

        with open(goal_file, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        goal_items = payload["goals"] if isinstance(payload, dict) else payload
        goal_ids = [
            str(item.get("goal_id", item.get("id", index)))
            for index, item in enumerate(goal_items)
        ]
        goals = np.asarray(
            [
                item.get("position_xyz_m", item.get("xyz", item.get("position")))
                for item in goal_items
            ],
            dtype=np.float32,
        )
        source_dirs = {
            str(item.get("source_dir", goal_id)): goal_id
            for item, goal_id in zip(goal_items, goal_ids)
        }
        return goal_ids, goals, source_dirs

    def _split_paths(self, paths, split):
        ratios = self.cfg.get("goal_data", {}).get(
            "split_ratios",
            {"train": 0.7, "val": 0.15, "test": 0.15},
        )
        train_ratio = float(ratios.get("train", 0.7))
        val_ratio = float(ratios.get("val", 0.15))
        by_target = {}
        for path in paths:
            by_target.setdefault(Path(path).parent.name, []).append(path)

        selected = []
        for target_id, target_paths in sorted(by_target.items()):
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

    def _load_segment(self, path):
        data_cfg = self.cfg.get("admittance_data", {})
        time_column = data_cfg.get("time_column", "time_s_ms")
        force_columns = data_cfg.get(
            "force_columns",
            ["control_fx_N", "control_fy_N", "control_fz_N"],
        )
        tcp_columns = data_cfg.get(
            "tcp_columns",
            ["tcp_x_m", "tcp_y_m", "tcp_z_m"],
        )
        with open(path, "r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"{path} is empty")
        required = [time_column] + list(force_columns) + list(tcp_columns)
        missing = [name for name in required if name not in rows[0]]
        if missing:
            raise KeyError(f"{path} missing required columns: {missing}")
        time_s = np.asarray(
            [self.parse_time_s(row[time_column]) for row in rows],
            dtype=np.float64,
        )
        force = np.asarray(
            [[row[name] for name in force_columns] for row in rows],
            dtype=np.float64,
        )
        tcp = np.asarray(
            [[row[name] for name in tcp_columns] for row in rows],
            dtype=np.float64,
        )
        return self.unique_monotonic(time_s, force, tcp)

    def load_demonstrations(self, split):
        goal_data = self.cfg.get("goal_data", {})
        manifests = [
            goal_data.get(f"{split}_manifest"),
            goal_data.get("raw_root"),
        ]
        if not any(manifests):
            raise FileNotFoundError(
                "Goal dataset has not been configured. "
                "Please set goal_data.raw_root or provide dataset manifests."
            )

        goal_ids, candidate_goals, source_dir_to_goal_id = self._load_goal_definition()
        manifest_path = goal_data.get(f"{split}_manifest")
        if manifest_path:
            with open(manifest_path, "r", encoding="utf-8") as handle:
                paths = [line.strip() for line in handle if line.strip()]
        else:
            raw_root = goal_data["raw_root"]
            pattern = self.cfg.get("admittance_data", {}).get(
                "log_pattern",
                "target_*/segment_*.txt",
            )
            paths = sorted(glob.glob(str(Path(raw_root) / pattern)))
            paths = self._split_paths(paths, split)

        sample_rate_hz = float(self.cfg.get("admittance_data", {}).get("sample_rate_hz", 100.0))
        min_length = int(self.cfg.get("window_sampling", {}).get("history_steps", 50))
        demos = []
        for path in paths:
            time_s, force, tcp = self._load_segment(path)
            target_time = self.make_target_time(time_s, sample_rate_hz)
            if len(target_time) < min_length:
                continue
            force_resampled = self.resample_array(time_s, force, target_time).astype(np.float32)
            tcp_resampled = self.resample_array(time_s, tcp, target_time).astype(np.float32)
            source_dir = Path(path).parent.name
            target_goal_id = source_dir_to_goal_id.get(source_dir, source_dir)
            progress = np.linspace(0.0, 1.0, len(target_time), dtype=np.float32)
            demos.append(
                RawGoalDemonstration(
                    demo_id=str(Path(path)),
                    force=force_resampled,
                    tcp=tcp_resampled,
                    candidate_goals=candidate_goals,
                    target_goal_id=target_goal_id,
                    goal_ids=goal_ids,
                    timestamps=target_time.astype(np.float32),
                    progress=progress,
                )
            )
        return demos


class GoalWindowDataset(Dataset):
    def __init__(
        self,
        demonstrations,
        hist_len=50,
        stride_steps=10,
        min_time_after_motion_start=0.5,
        max_progress=0.5,
    ):
        self.demonstrations = list(demonstrations)
        self.hist_len = int(hist_len)
        self.stride_steps = int(stride_steps)
        self.min_time_after_motion_start = float(min_time_after_motion_start)
        self.max_progress = float(max_progress)
        self.samples = []
        self._validate_and_index()

    def _validate_and_index(self):
        for demo_index, demo in enumerate(self.demonstrations):
            force = np.asarray(demo.force, dtype=np.float32)
            tcp = np.asarray(demo.tcp, dtype=np.float32)
            if force.ndim != 2 or force.shape[-1] != 3:
                raise ValueError(f"demo {demo.demo_id}: force must be [T,3], got {force.shape}")
            if tcp.ndim != 2 or tcp.shape[-1] != 3:
                raise ValueError(f"demo {demo.demo_id}: tcp must be [T,3], got {tcp.shape}")
            if len(force) != len(tcp):
                raise ValueError(f"demo {demo.demo_id}: force/tcp length mismatch")
            if len(force) < self.hist_len:
                continue
            goals = np.asarray(demo.candidate_goals, dtype=np.float32)
            if goals.ndim != 2 or goals.shape[-1] != 3 or len(goals) == 0:
                raise ValueError(
                    f"demo {demo.demo_id}: candidate_goals must be [M,3], got {goals.shape}"
                )
            goal_ids = demo.goal_ids or list(range(len(goals)))
            if len(goal_ids) != len(goals):
                raise ValueError(f"demo {demo.demo_id}: goal_ids length mismatch")
            if demo.target_goal_id not in goal_ids:
                raise ValueError(f"demo {demo.demo_id}: target_goal_id is not in goal_ids")

            for t in range(self.hist_len - 1, len(force), self.stride_steps):
                if demo.timestamps is not None:
                    elapsed = float(demo.timestamps[t] - demo.timestamps[0])
                    if elapsed < self.min_time_after_motion_start:
                        continue
                if demo.progress is not None and float(demo.progress[t]) > self.max_progress:
                    continue
                self.samples.append((demo_index, t))

        if not self.samples:
            raise RuntimeError(
                "No valid goal windows. V1 requires a full configured history and does not "
                "construct early windows with zero padding."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        demo_index, t = self.samples[idx]
        demo = self.demonstrations[demo_index]
        force = np.asarray(demo.force, dtype=np.float32)
        tcp = np.asarray(demo.tcp, dtype=np.float32)
        candidate_goals = np.asarray(demo.candidate_goals, dtype=np.float32)
        goal_ids = demo.goal_ids or list(range(len(candidate_goals)))
        force_history = force[t - self.hist_len + 1:t + 1]
        dforce_history = np.zeros_like(force_history, dtype=np.float32)
        if len(force_history) > 1:
            dforce_history[1:] = force_history[1:] - force_history[:-1]
        current_tcp = tcp[t]
        target_goal_index = goal_ids.index(demo.target_goal_id)
        timestamp = float(demo.timestamps[t]) if demo.timestamps is not None else float(t)
        progress = float(demo.progress[t]) if demo.progress is not None else None
        return {
            "force_history": torch.tensor(force_history, dtype=torch.float32),
            "dforce_history": torch.tensor(dforce_history, dtype=torch.float32),
            "current_tcp": torch.tensor(current_tcp, dtype=torch.float32),
            "candidate_goals": torch.tensor(candidate_goals, dtype=torch.float32),
            "relative_goals": torch.tensor(candidate_goals - current_tcp, dtype=torch.float32),
            "goal_mask": torch.ones(len(candidate_goals), dtype=torch.bool),
            "target_goal_index": torch.tensor(target_goal_index, dtype=torch.long),
            "goal_ids": list(goal_ids),
            "demo_id": demo.demo_id,
            "timestamp": torch.tensor(timestamp, dtype=torch.float32),
            "progress": None if progress is None else torch.tensor(progress, dtype=torch.float32),
        }


def split_demonstrations(demonstrations, train_ids=None, val_ids=None, test_ids=None):
    """Split complete demonstrations before windowing to avoid leakage."""
    buckets = {"train": [], "val": [], "test": []}
    id_sets = {
        "train": set(train_ids or []),
        "val": set(val_ids or []),
        "test": set(test_ids or []),
    }
    for demo in demonstrations:
        matched = False
        for split, ids in id_sets.items():
            if demo.demo_id in ids:
                buckets[split].append(demo)
                matched = True
                break
        if not matched:
            buckets["train"].append(demo)
    return buckets


def goal_padding_collate(batch):
    batch_size = len(batch)
    max_goals = max(item["candidate_goals"].shape[0] for item in batch)
    if max_goals <= 0:
        raise ValueError("Each sample must contain at least one candidate goal.")

    force_history = torch.stack([item["force_history"] for item in batch], dim=0)
    dforce_history = torch.stack([item["dforce_history"] for item in batch], dim=0)
    current_tcp = torch.stack([item["current_tcp"] for item in batch], dim=0)
    candidate_goals = torch.zeros(batch_size, max_goals, 3, dtype=torch.float32)
    relative_goals = torch.zeros(batch_size, max_goals, 3, dtype=torch.float32)
    goal_mask = torch.zeros(batch_size, max_goals, dtype=torch.bool)
    goal_ids = []

    for index, item in enumerate(batch):
        count = item["candidate_goals"].shape[0]
        candidate_goals[index, :count] = item["candidate_goals"]
        relative_goals[index, :count] = item["relative_goals"]
        goal_mask[index, :count] = item.get("goal_mask", torch.ones(count, dtype=torch.bool))
        goal_ids.append(list(item.get("goal_ids", range(count))))

    return {
        "force_history": force_history,
        "dforce_history": dforce_history,
        "current_tcp": current_tcp,
        "candidate_goals": candidate_goals,
        "relative_goals": relative_goals,
        "goal_mask": goal_mask,
        "target_goal_index": torch.stack([item["target_goal_index"] for item in batch], dim=0),
        "goal_ids": goal_ids,
        "demo_id": [item["demo_id"] for item in batch],
        "timestamp": torch.stack([item["timestamp"] for item in batch], dim=0),
        "progress": [
            item["progress"] for item in batch
        ],
    }
