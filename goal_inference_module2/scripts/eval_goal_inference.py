import argparse
import os
import sys

MODULE2_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(MODULE2_ROOT, ".."))
sys.path.insert(0, WORKSPACE_ROOT)
os.chdir(MODULE2_ROOT)

import torch
from torch.utils.data import DataLoader

from goal_inference_module2.scripts.train_goal_inference import build_goal_net
from goal_inference_module2.src.datasets.goal_cache_dataset import (
    CachedGoalDataset,
    cached_goal_collate,
)
from intent_shared.module1_bridge import load_yaml


@torch.no_grad()
def evaluate_with_breakdown(model, loader, device):
    model.eval()
    losses = []
    total = 0
    correct = 0
    confusion = {}
    per_goal = {}
    for batch in loader:
        pred_delta_m = batch["pred_delta_m"].to(device)
        relative_goals = batch["relative_goals"].to(device)
        goal_mask = batch["goal_mask"].to(device)
        target = batch["target_goal_index"].to(device)
        output = model(pred_delta_m, relative_goals, goal_mask)
        losses.append(float(torch.nn.functional.cross_entropy(output["masked_logits"], target)))
        pred = output["masked_logits"].argmax(dim=-1)
        correct += int((pred == target).sum())
        total += int(target.numel())

        for row, target_index, pred_index in zip(batch["goal_ids"], target.cpu().tolist(), pred.cpu().tolist()):
            target_id = str(row[target_index])
            pred_id = str(row[pred_index])
            confusion.setdefault(target_id, {})
            confusion[target_id][pred_id] = confusion[target_id].get(pred_id, 0) + 1
            goal_total, goal_correct = per_goal.get(target_id, (0, 0))
            per_goal[target_id] = (goal_total + 1, goal_correct + int(target_id == pred_id))

    return {
        "loss": sum(losses) / max(len(losses), 1),
        "accuracy": correct / max(total, 1),
        "confusion": confusion,
        "per_goal": per_goal,
    }


def print_breakdown(metrics):
    goal_ids = sorted(
        set(metrics["confusion"].keys())
        | {pred_id for row in metrics["confusion"].values() for pred_id in row}
    )
    print("confusion_matrix rows=true cols=pred")
    print(",".join(["true\\pred"] + goal_ids))
    for true_id in goal_ids:
        row = metrics["confusion"].get(true_id, {})
        print(",".join([true_id] + [str(row.get(pred_id, 0)) for pred_id in goal_ids]))
    print("per_goal_accuracy")
    for goal_id in goal_ids:
        total, correct = metrics["per_goal"].get(goal_id, (0, 0))
        acc = correct / max(total, 1)
        print(f"{goal_id}: accuracy={acc:.4f} correct={correct} total={total}")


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
    metrics = evaluate_with_breakdown(model, loader, device)
    print(f"{split} loss={metrics['loss']:.6f} accuracy={metrics['accuracy']:.4f}")
    print_breakdown(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/goal_inference.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()
    main(args.config, args.checkpoint, args.split)
