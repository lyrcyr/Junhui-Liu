import argparse
import os
import sys

MODULE2_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(MODULE2_ROOT, ".."))
sys.path.insert(0, WORKSPACE_ROOT)
os.chdir(MODULE2_ROOT)

import torch
from torch.utils.data import DataLoader

from goal_inference_module2.scripts.train_goal_inference import build_goal_net, evaluate
from goal_inference_module2.src.datasets.goal_cache_dataset import (
    CachedGoalDataset,
    cached_goal_collate,
)
from intent_shared.module1_bridge import load_yaml


def main(config_path, checkpoint_path, split):
    cfg = load_yaml(config_path)
    device = cfg["train"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Use CPU instead.")
        device = "cpu"
    model = build_goal_net(cfg, device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["goal_inference"])
    dataset = CachedGoalDataset(cfg["goal_data"]["cache_root"], split)
    loader = DataLoader(
        dataset,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"].get("num_workers", 0),
        collate_fn=cached_goal_collate,
    )
    metrics = evaluate(model, loader, device)
    print(f"{split} loss={metrics['loss']:.6f} accuracy={metrics['accuracy']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/goal_inference.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()
    main(args.config, args.checkpoint, args.split)
