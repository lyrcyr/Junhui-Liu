import argparse
import os
import sys

MODULE2_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(MODULE2_ROOT, ".."))
sys.path.insert(0, WORKSPACE_ROOT)
os.chdir(MODULE2_ROOT)

import torch
from torch.utils.data import DataLoader

from goal_inference_module2.src.datasets.goal_cache_dataset import (
    CachedGoalDataset,
    cached_goal_collate,
)
from goal_inference_module2.src.models.goal_inference import GoalInferenceNet
from goal_inference_module2.scripts.build_goal_dataset import main as build_goal_dataset
from intent_shared.module1_bridge import ensure_dir, load_yaml, set_seed


def build_goal_net(cfg, device):
    goal_cfg = cfg.get("goal_inference", {})
    trajectory_cfg = goal_cfg.get("trajectory", cfg.get("trajectory", {}))
    scorer_cfg = goal_cfg.get("scorer", cfg.get("scorer", {}))
    normalization_cfg = goal_cfg.get("normalization", cfg.get("normalization", {}))
    return GoalInferenceNet(
        num_sample_points=trajectory_cfg.get("num_sample_points", 10),
        trajectory_position_scale=trajectory_cfg.get(
            "position_scale",
            normalization_cfg.get("trajectory_position_scale", 0.8),
        ),
        scorer_hidden_dims=scorer_cfg.get("hidden_dims", [64, 32]),
        eps=goal_cfg.get("eps", 1e-8),
    ).to(device)


def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_count = 0
    for batch in dataloader:
        pred_delta_m = batch["pred_delta_m"].to(device)
        relative_goals = batch["relative_goals"].to(device)
        goal_mask = batch["goal_mask"].to(device)
        target = batch["target_goal_index"].to(device)

        output = model(pred_delta_m, relative_goals, goal_mask)
        loss = torch.nn.functional.cross_entropy(output["masked_logits"], target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.detach()) * pred_delta_m.shape[0]
        total_count += pred_delta_m.shape[0]
    return total_loss / max(total_count, 1)


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    total = 0
    correct = 0
    losses = []
    for batch in dataloader:
        pred_delta_m = batch["pred_delta_m"].to(device)
        relative_goals = batch["relative_goals"].to(device)
        goal_mask = batch["goal_mask"].to(device)
        target = batch["target_goal_index"].to(device)
        output = model(pred_delta_m, relative_goals, goal_mask)
        losses.append(float(torch.nn.functional.cross_entropy(output["masked_logits"], target)))
        pred = output["masked_logits"].argmax(dim=-1)
        correct += int((pred == target).sum())
        total += int(target.numel())
    return {
        "loss": sum(losses) / max(len(losses), 1),
        "accuracy": correct / max(total, 1),
    }


def cache_ready(cache_root):
    return all(
        os.path.isdir(os.path.join(cache_root, split))
        and any(name.endswith(".npz") for name in os.listdir(os.path.join(cache_root, split)))
        for split in ["train", "val"]
    )


def checkpoint_epoch(path):
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        return int(name.split("_")[-1])
    except ValueError:
        return -1


def latest_goal_checkpoint(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return None
    paths = [
        os.path.join(checkpoint_dir, name)
        for name in os.listdir(checkpoint_dir)
        if name.startswith("goal_epoch_") and name.endswith(".pt")
    ]
    if not paths:
        return None
    return max(paths, key=checkpoint_epoch)


def main(
    config_path,
    rebuild_cache=False,
    max_cache_samples_per_split=None,
    resume_latest=False,
    resume_checkpoint=None,
    extra_epochs=None,
):
    cfg = load_yaml(config_path)
    set_seed(cfg["project"]["seed"])
    device = cfg["train"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Use CPU instead.")
        device = "cpu"

    cache_root = cfg["goal_data"]["cache_root"]
    if rebuild_cache or not cache_ready(cache_root):
        if not cfg.get("goal_data", {}).get("raw_root") and not cfg.get("goal_data", {}).get("train_manifest"):
            raise FileNotFoundError(
                "Goal dataset has not been configured. "
                "Please set goal_data.raw_root or provide dataset manifests."
            )
        reason = "rebuild requested" if rebuild_cache else f"cache missing: {cache_root}"
        print(f"Building goal dataset cache first ({reason})...")
        build_goal_dataset(
            config_path,
            max_samples_per_split=max_cache_samples_per_split,
        )
    goal_training = cfg.get("goal_training", cfg["train"])
    train_dataset = CachedGoalDataset(cache_root, "train")
    val_dataset = CachedGoalDataset(cache_root, "val")
    train_loader = DataLoader(
        train_dataset,
        batch_size=goal_training["batch_size"],
        shuffle=True,
        num_workers=goal_training.get("num_workers", cfg["train"].get("num_workers", 0)),
        collate_fn=cached_goal_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"].get("num_workers", 0),
        collate_fn=cached_goal_collate,
    )

    model = build_goal_net(cfg, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=goal_training["lr"],
        weight_decay=goal_training["weight_decay"],
    )
    ensure_dir(cfg["paths"]["checkpoints"])

    start_epoch = 0
    if resume_latest or resume_checkpoint:
        checkpoint_path = resume_checkpoint
        if resume_latest:
            checkpoint_path = latest_goal_checkpoint(cfg["paths"]["checkpoints"])
            if checkpoint_path is None:
                raise FileNotFoundError(
                    f"No goal_epoch_*.pt checkpoint found in {cfg['paths']['checkpoints']}"
                )
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["goal_inference"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", checkpoint_epoch(checkpoint_path)))
        print(f"Resumed Module2 checkpoint: {checkpoint_path} at epoch {start_epoch}")

    train_epochs = int(goal_training["epochs"] if extra_epochs is None else extra_epochs)
    end_epoch = start_epoch + train_epochs
    for epoch in range(start_epoch, end_epoch):
        loss = train_one_epoch(model, train_loader, optimizer, device)
        metrics = evaluate(model, val_loader, device)
        print(
            f"Epoch [{epoch + 1}/{end_epoch}] "
            f"loss={loss:.6f} val_loss={metrics['loss']:.6f} "
            f"val_acc={metrics['accuracy']:.4f}"
        )
        save_every = goal_training.get("save_every", cfg["train"].get("save_every", 1))
        if (epoch + 1) % save_every == 0:
            path = os.path.join(cfg["paths"]["checkpoints"], f"goal_epoch_{epoch + 1}.pt")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "goal_inference": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg,
                    "module": "goal_inference_future_relative_v2",
                },
                path,
            )
            print(f"Saved checkpoint: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/goal_inference.yaml")
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Build goal dataset cache before training even if cache files already exist.",
    )
    parser.add_argument(
        "--max-cache-samples-per-split",
        type=int,
        default=None,
        help="Optional cache sample limit for quick smoke runs.",
    )
    parser.add_argument(
        "--resume-latest",
        action="store_true",
        help="Resume from the latest goal_epoch_*.pt in paths.checkpoints.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        default=None,
        help="Resume from an explicit Module2 checkpoint path.",
    )
    parser.add_argument(
        "--extra-epochs",
        type=int,
        default=None,
        help="Number of additional epochs to train after the resumed epoch. "
        "If omitted, goal_training.epochs is used as the number of epochs to run.",
    )
    args = parser.parse_args()
    main(
        args.config,
        rebuild_cache=args.rebuild_cache,
        max_cache_samples_per_split=args.max_cache_samples_per_split,
        resume_latest=args.resume_latest,
        resume_checkpoint=args.resume_checkpoint,
        extra_epochs=args.extra_epochs,
    )
