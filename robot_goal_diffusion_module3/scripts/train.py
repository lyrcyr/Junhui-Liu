import argparse
import json
import os
import sys

MODULE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(MODULE_ROOT, ".."))
sys.path.insert(0, WORKSPACE_ROOT)

import torch
from torch.utils.data import DataLoader

from robot_goal_diffusion_module3.scripts.build_dataset import build_cache
from robot_goal_diffusion_module3.src.datasets.robot_goal_dataset import RobotGoalDataset, RobotGoalDatasetAdapter
from robot_goal_diffusion_module3.src.models.build import build_model
from robot_goal_diffusion_module3.src.trainers.trainer import train_one_epoch, validate_one_epoch
from robot_goal_diffusion_module3.src.utils.checkpoint import save_checkpoint
from robot_goal_diffusion_module3.src.utils.config import device_from_cfg, ensure_dir, load_yaml, resolve_path, set_seed
from robot_goal_diffusion_module3.src.utils.normalization import compute_normalization_stats, to_serializable_stats


def make_datasets(cfg):
    adapter = RobotGoalDatasetAdapter(cfg)
    hist_len = cfg["data"]["hist_len"]
    pred_len = cfg["data"]["pred_len"]
    stride = cfg["data"].get("stride_steps", 10)
    max_samples = cfg["data"].get("max_samples_per_split")
    train_raw = RobotGoalDataset(
        adapter.load_demonstrations("train"),
        hist_len,
        pred_len,
        stride,
        normalization=None,
        max_samples=max_samples,
    )
    normalization = compute_normalization_stats([train_raw], eps=cfg["normalization"].get("eps", 1e-8))
    train_ds = RobotGoalDataset(
        adapter.load_demonstrations("train"),
        hist_len,
        pred_len,
        stride,
        normalization=normalization,
        max_samples=max_samples,
    )
    val_ds = RobotGoalDataset(
        adapter.load_demonstrations("val"),
        hist_len,
        pred_len,
        stride,
        normalization=normalization,
        max_samples=max_samples,
    )
    return train_ds, val_ds, normalization


def main(config_path, build_cache_first=False):
    cfg = load_yaml(config_path)
    set_seed(cfg["project"]["seed"])
    if build_cache_first:
        build_cache(config_path)
    device = device_from_cfg(cfg)
    train_ds, val_ds, normalization = make_datasets(cfg)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["data"].get("num_workers", 0)),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["eval"].get("batch_size", cfg["data"]["batch_size"])),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 0)),
    )
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    checkpoint_dir = resolve_path(cfg["paths"]["checkpoints"])
    log_dir = resolve_path(cfg["paths"]["logs"])
    ensure_dir(checkpoint_dir)
    ensure_dir(log_dir)
    best_val = float("inf")
    global_step = 0
    history = []
    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = validate_one_epoch(model, val_loader, device)
        global_step += len(train_loader)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch} train_loss={train_loss:.8f} val_loss={val_loss:.8f}")
        with open(log_dir / "training_history.json", "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(
                checkpoint_dir / "best.pt",
                model,
                optimizer,
                epoch,
                global_step,
                cfg,
                to_serializable_stats(normalization),
                best_val,
            )
        if epoch % int(cfg["training"].get("save_every", 10)) == 0:
            save_checkpoint(
                checkpoint_dir / f"epoch_{epoch}.pt",
                model,
                optimizer,
                epoch,
                global_step,
                cfg,
                to_serializable_stats(normalization),
                best_val,
            )
    save_checkpoint(
        checkpoint_dir / "last.pt",
        model,
        optimizer,
        int(cfg["training"]["epochs"]),
        global_step,
        cfg,
        to_serializable_stats(normalization),
        best_val,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--build-cache", action="store_true")
    args = parser.parse_args()
    main(args.config, build_cache_first=args.build_cache)

