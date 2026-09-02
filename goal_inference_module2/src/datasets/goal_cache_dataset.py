import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class CachedGoalDataset(Dataset):
    def __init__(self, cache_root, split):
        split_dir = os.path.join(cache_root, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Cached goal split does not exist: {split_dir}")
        self.paths = sorted(glob.glob(os.path.join(split_dir, "*.npz")))
        if not self.paths:
            raise FileNotFoundError(f"No cached goal .npz files found in {split_dir}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        with np.load(path, allow_pickle=True) as data:
            return {
                "pred_delta_m": torch.tensor(data["pred_delta_m"], dtype=torch.float32),
                "relative_goals": torch.tensor(data["relative_goals"], dtype=torch.float32),
                "candidate_goals": torch.tensor(data["candidate_goals"], dtype=torch.float32),
                "current_tcp": torch.tensor(data["current_tcp"], dtype=torch.float32),
                "goal_mask": torch.ones(data["relative_goals"].shape[0], dtype=torch.bool),
                "target_goal_index": torch.tensor(int(data["target_goal_index"]), dtype=torch.long),
                "goal_ids": list(data["goal_ids"].tolist()),
                "demo_id": str(data["demo_id"].item()),
                "timestamp": torch.tensor(float(data["timestamp"]), dtype=torch.float32),
            }


def cached_goal_collate(batch):
    batch_size = len(batch)
    max_goals = max(item["candidate_goals"].shape[0] for item in batch)
    candidate_goals = torch.zeros(batch_size, max_goals, 3, dtype=torch.float32)
    relative_goals = torch.zeros(batch_size, max_goals, 3, dtype=torch.float32)
    goal_mask = torch.zeros(batch_size, max_goals, dtype=torch.bool)

    for index, item in enumerate(batch):
        count = item["candidate_goals"].shape[0]
        candidate_goals[index, :count] = item["candidate_goals"]
        relative_goals[index, :count] = item["relative_goals"]
        goal_mask[index, :count] = item.get("goal_mask", torch.ones(count, dtype=torch.bool))

    return {
        "pred_delta_m": torch.stack([item["pred_delta_m"] for item in batch], dim=0),
        "candidate_goals": candidate_goals,
        "relative_goals": relative_goals,
        "goal_mask": goal_mask,
        "current_tcp": torch.stack([item["current_tcp"] for item in batch], dim=0),
        "target_goal_index": torch.stack(
            [item["target_goal_index"] for item in batch],
            dim=0,
        ),
        "goal_ids": [list(item["goal_ids"]) for item in batch],
        "demo_id": [item["demo_id"] for item in batch],
        "timestamp": torch.stack([item["timestamp"] for item in batch], dim=0),
    }
