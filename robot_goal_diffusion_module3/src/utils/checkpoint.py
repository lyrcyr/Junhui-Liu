from pathlib import Path

import torch


def save_checkpoint(path, model, optimizer, epoch, global_step, config, normalization, best_val_loss):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "epoch": int(epoch),
            "global_step": int(global_step),
            "config": config,
            "normalization": normalization,
            "best_val_loss": float(best_val_loss),
        },
        path,
    )


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint

