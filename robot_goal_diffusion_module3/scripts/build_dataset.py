import argparse
import json
import os
import sys

MODULE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(MODULE_ROOT, ".."))
sys.path.insert(0, WORKSPACE_ROOT)

import numpy as np

from robot_goal_diffusion_module3.src.datasets.robot_goal_dataset import (
    RobotGoalDataset,
    RobotGoalDatasetAdapter,
)
from robot_goal_diffusion_module3.src.utils.config import ensure_dir, load_yaml, resolve_path, set_seed
from robot_goal_diffusion_module3.src.utils.normalization import compute_normalization_stats, to_serializable_stats


def save_split_cache(dataset, split_dir):
    ensure_dir(split_dir)
    manifest = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        payload = {
            "robot_delta_history": item["robot_delta_history"].numpy().astype(np.float32),
            "goal_relative_history": item["goal_relative_history"].numpy().astype(np.float32),
            "future_robot_delta": item["future_robot_delta"].numpy().astype(np.float32),
            "goal_position": item["goal_position"].numpy().astype(np.float32),
            "current_tcp": item["current_tcp"].numpy().astype(np.float32),
            "goal_distance": np.asarray(float(item["goal_distance"]), dtype=np.float32),
            "current_index": np.asarray(int(item["current_index"]), dtype=np.int64),
            "goal_id": np.asarray(item["goal_id"], dtype=object),
            "demo_id": np.asarray(item["demo_id"], dtype=object),
        }
        path = os.path.join(split_dir, f"{idx:08d}.npz")
        np.savez_compressed(path, **payload)
        manifest.append(path)
    return manifest


def build_cache(config_path):
    cfg = load_yaml(config_path)
    set_seed(cfg["project"]["seed"])
    adapter = RobotGoalDatasetAdapter(cfg)
    hist_len = cfg["data"]["hist_len"]
    pred_len = cfg["data"]["pred_len"]
    stride = cfg["data"].get("stride_steps", 10)

    raw_train = RobotGoalDataset(
        adapter.load_demonstrations("train"),
        hist_len=hist_len,
        pred_len=pred_len,
        stride_steps=stride,
        normalization=None,
        max_samples=cfg["data"].get("max_samples_per_split"),
    )
    normalization = compute_normalization_stats([raw_train], eps=cfg["normalization"].get("eps", 1e-8))
    cache_root = resolve_path(cfg["data"]["cache_root"])
    ensure_dir(cache_root)
    with open(cache_root / "normalization.json", "w", encoding="utf-8") as handle:
        json.dump(to_serializable_stats(normalization), handle, indent=2)

    summary = {"normalization": str(cache_root / "normalization.json"), "splits": {}}
    for split in ["train", "val", "test"]:
        dataset = RobotGoalDataset(
            adapter.load_demonstrations(split),
            hist_len=hist_len,
            pred_len=pred_len,
            stride_steps=stride,
            normalization=normalization,
            max_samples=cfg["data"].get("max_samples_per_split"),
        )
        files = save_split_cache(dataset, cache_root / split)
        summary["splits"][split] = {"num_samples": len(files), "dir": str(cache_root / split)}
    with open(cache_root / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    build_cache(args.config)


if __name__ == "__main__":
    main()

