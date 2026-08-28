import argparse
import csv
import glob
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.trajectory_dataset import (
    MultiTrajectoryDataset,
    denormalize_action,
    resolve_sample_stride,
)
from src.models.condition_encoder import ConditionEncoder
from src.models.conditional_unet1d import ConditionalUnet1D
from src.models.diffusion import GaussianDiffusion1D
from src.trainers.evaluation import ddim_sample
from src.trainers.scheduler import (
    build_beta_schedule,
    get_scheduler_cfg,
    validate_checkpoint_objective,
)
from src.utils.seed import set_seed


POSITION_SCALE = 1000.0
POSITION_UNIT = "mm"


def use_optimized_actions_from_cfg(cfg):
    return bool(cfg.get("action_optimization", {}).get("enabled", False))


def load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def load_normalization(checkpoint):
    normalization = {}
    for key in [
        "force_mean",
        "force_std",
        "delta_force_mean",
        "delta_force_std",
        "traj_mean",
        "traj_std",
        "delta_delta_traj_mean",
        "delta_delta_traj_std",
        "action_mean",
        "action_std",
    ]:
        normalization[key] = np.asarray(checkpoint["normalization"][key], dtype=np.float32)
    normalization["force_mode"] = checkpoint["normalization"].get("force_mode", "gaussian")
    normalization["delta_force_mode"] = checkpoint["normalization"].get(
        "delta_force_mode", "gaussian"
    )
    normalization["traj_mode"] = checkpoint["normalization"].get("traj_mode", "gaussian")
    normalization["delta_delta_traj_mode"] = checkpoint["normalization"].get(
        "delta_delta_traj_mode",
        "gaussian"
    )
    normalization["action_mode"] = checkpoint["normalization"].get("action_mode", "gaussian")
    return normalization


def build_dataset(cfg, normalization):
    use_optimized_actions = use_optimized_actions_from_cfg(cfg)
    data_dir = (
        cfg["paths"].get("optimized_action_data", cfg["paths"]["processed_data"])
        if use_optimized_actions
        else cfg["paths"]["processed_data"]
    )
    npz_files = sorted(
        glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True)
    )
    if not npz_files:
        raise FileNotFoundError(f"No trajectory npz files found in {data_dir}")
    trajectories = []
    for path in npz_files:
        with np.load(path) as data:
            if use_optimized_actions and "action" not in data:
                raise KeyError(
                    f"{path} has no 'action' array. Run "
                    "`python scripts/optimize_all_action_trajectories.py`."
                )
            action = data["action"].astype(np.float32) if "action" in data else None
            trajectories.append(
                {
                    "path": path,
                    "force": data["force"].astype(np.float32),
                    "traj": data["traj"].astype(np.float32),
                    "action": action,
                }
            )

    return MultiTrajectoryDataset(
        trajectories=trajectories,
        hist_len=cfg["data"]["hist_len"],
        pred_len=cfg["data"]["pred_len"],
        normalization=normalization,
        axis_mode=cfg["data"].get("axis_mode", "joint_xy"),
        axis_dim=cfg["data"].get("raw_traj_dim", cfg["data"]["traj_dim"]),
        sample_stride=resolve_sample_stride(
            cfg["data"].get("sample_interval_ms", 10),
            cfg["data"].get("source_interval_ms", 10),
        ),
    )


def build_models(cfg, checkpoint, device):
    validate_checkpoint_objective(checkpoint)
    scheduler_cfg = get_scheduler_cfg(cfg)
    global_cond_dim = cfg["model"].get("condition_dim", 1280)

    condition_encoder = ConditionEncoder(
        force_dim=cfg["data"]["force_dim"],
        traj_dim=cfg["data"]["traj_dim"],
        tcn_feature_dim=cfg["model"].get("tcn_feature_dim", 32),
        reduced_feature_dim=cfg["model"].get("reduced_feature_dim", 320),
        condition_dim=global_cond_dim,
        hist_len=cfg["data"]["hist_len"],
        pred_len=cfg["data"]["pred_len"],
    ).to(device)

    denoiser = ConditionalUnet1D(
        input_dim=cfg["data"]["traj_dim"],
        local_cond_dim=None,
        global_cond_dim=global_cond_dim,
        diffusion_step_embed_dim=cfg["model"]["unet"]["diffusion_step_embed_dim"],
        down_dims=cfg["model"]["unet"]["down_dims"],
        kernel_size=cfg["model"]["unet"]["kernel_size"],
        n_groups=cfg["model"]["unet"]["n_groups"],
        cond_predict_scale=cfg["model"]["unet"]["cond_predict_scale"],
    ).to(device)

    diffusion = GaussianDiffusion1D(
        denoiser=denoiser,
        betas=build_beta_schedule(scheduler_cfg),
        prediction_type=scheduler_cfg.get("prediction_type", "x0"),
        loss_type=scheduler_cfg.get("loss_type", "x0_mse"),
    ).to(device)

    condition_encoder.load_state_dict(checkpoint["condition_encoder"])
    diffusion.load_state_dict(checkpoint["diffusion"])
    condition_encoder.eval()
    diffusion.eval()
    return condition_encoder, diffusion


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate_steps(
    condition_encoder,
    diffusion,
    dataloader,
    cfg,
    normalization,
    device,
    ddim_steps,
    eta,
    max_batches,
):
    set_seed(cfg["project"]["seed"])
    synchronize(device)
    start_time = time.perf_counter()

    squared_error_sum = 0.0
    element_count = 0
    distance_sum = 0.0
    distance_count = 0
    final_distance_sum = 0.0
    sample_count = 0
    batch_count = 0
    all_distances = []
    final_distances = []

    for batch_idx, batch in enumerate(dataloader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        force_hist = batch["force_hist"].to(device)
        delta_force_hist = batch["delta_force_hist"].to(device)
        traj_future = batch["traj_future"].to(device)

        condition = condition_encoder(
            force_hist,
            delta_force_hist
        )
        pred = ddim_sample(
            diffusion=diffusion,
            condition=condition,
            horizon=cfg["data"]["pred_len"],
            traj_dim=cfg["data"]["traj_dim"],
            ddim_steps=ddim_steps,
            eta=eta,
        )

        pred_np = pred.detach().cpu().numpy()
        target_np = traj_future.detach().cpu().numpy()
        current_real_np = dataloader.dataset.get_current_traj(
            batch["traj_id"].detach().cpu().numpy(),
            batch["t"].detach().cpu().numpy(),
            batch.get("axis").detach().cpu().numpy() if "axis" in batch else None
        )
        pred_delta_np = denormalize_action(pred_np, normalization).astype(np.float32)
        target_delta_np = denormalize_action(target_np, normalization).astype(np.float32)
        pred_real_np = current_real_np + np.cumsum(pred_delta_np, axis=1)
        target_real_np = current_real_np + np.cumsum(target_delta_np, axis=1)

        diff = (pred_real_np - target_real_np) * POSITION_SCALE
        distances = np.linalg.norm(diff, axis=-1)

        squared_error_sum += float(np.sum(diff ** 2))
        element_count += int(diff.size)
        distance_sum += float(np.sum(distances))
        distance_count += int(distances.size)
        final_distance_sum += float(np.sum(distances[:, -1]))
        sample_count += int(distances.shape[0])
        batch_count += 1
        all_distances.append(distances.reshape(-1))
        final_distances.append(distances[:, -1])

    synchronize(device)
    elapsed_s = time.perf_counter() - start_time
    all_distances = np.concatenate(all_distances)
    final_distances = np.concatenate(final_distances)

    return {
        "ddim_steps": ddim_steps,
        "ddim_eta": eta,
        "num_batches": batch_count,
        "num_samples": sample_count,
        "unit": POSITION_UNIT,
        "mse_unit": f"{POSITION_UNIT}^2",
        "mse": squared_error_sum / element_count,
        "ade": distance_sum / distance_count,
        "fde": final_distance_sum / sample_count,
        "distance_p95": float(np.percentile(all_distances, 95)),
        "distance_p99": float(np.percentile(all_distances, 99)),
        "fde_p95": float(np.percentile(final_distances, 95)),
        "fde_p99": float(np.percentile(final_distances, 99)),
        "elapsed_s": elapsed_s,
        "ms_per_batch": elapsed_s * 1000.0 / batch_count,
        "ms_per_sample": elapsed_s * 1000.0 / sample_count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/checkpoints/epoch_200.pt")
    parser.add_argument("--steps", nargs="+", type=int, default=[10, 20, 40])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="outputs/eval/ddim_steps_metrics_timed_epoch_200.csv")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")

    device = torch.device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    cfg = checkpoint["config"]
    normalization = load_normalization(checkpoint)

    dataset = build_dataset(cfg, normalization)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    condition_encoder, diffusion = build_models(cfg, checkpoint, device)
    eta = float(cfg["scheduler"].get("ddim_eta", 0.0))
    max_batches = int(cfg.get("eval", {}).get("max_batches", 0))

    rows = []
    for ddim_steps in args.steps:
        row = evaluate_steps(
            condition_encoder=condition_encoder,
            diffusion=diffusion,
            dataloader=dataloader,
            cfg=cfg,
            normalization=normalization,
            device=device,
            ddim_steps=ddim_steps,
            eta=eta,
            max_batches=max_batches,
        )
        row["checkpoint"] = args.checkpoint
        row["epoch"] = checkpoint.get("epoch")
        row["device"] = str(device)
        if device.type == "cuda":
            row["device_name"] = torch.cuda.get_device_name(device)
        else:
            row["device_name"] = "cpu"
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
