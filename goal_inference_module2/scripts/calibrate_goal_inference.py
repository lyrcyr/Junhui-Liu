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
def collect_logits(model, loader, device):
    model.eval()
    logits_list = []
    targets = []
    for batch in loader:
        output = model(
            batch["pred_delta_m"].to(device),
            batch["relative_goals"].to(device),
            batch["goal_mask"].to(device),
        )
        logits_list.append(output["masked_logits"].cpu())
        targets.append(batch["target_goal_index"].cpu())
    return torch.cat(logits_list, dim=0), torch.cat(targets, dim=0)


def expected_calibration_error(probs, targets, bins=10):
    confidence, prediction = probs.max(dim=-1)
    correct = prediction.eq(targets)
    ece = torch.zeros(())
    for low in torch.linspace(0, 1, bins + 1)[:-1]:
        high = low + 1.0 / bins
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            ece += mask.float().mean() * (
                correct[mask].float().mean() - confidence[mask].mean()
            ).abs()
    return float(ece)


def main(config_path, checkpoint_path):
    cfg = load_yaml(config_path)
    device = cfg["train"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model = build_goal_net(cfg, device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["goal_inference"])
    dataset = CachedGoalDataset(cfg["goal_data"]["cache_root"], "val")
    loader = DataLoader(
        dataset,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=False,
        collate_fn=cached_goal_collate,
    )
    logits, targets = collect_logits(model, loader, device)
    best = None
    for temperature in torch.linspace(0.5, 5.0, 46):
        probs = torch.softmax(logits / temperature, dim=-1)
        nll = torch.nn.functional.nll_loss(torch.log(probs.clamp_min(1e-12)), targets)
        ece = expected_calibration_error(probs, targets)
        item = (float(nll), ece, float(temperature))
        if best is None or item < best:
            best = item
    print(f"best_temperature={best[2]:.3f} val_nll={best[0]:.6f} val_ece={best[1]:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/goal_inference.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    main(args.config, args.checkpoint)
