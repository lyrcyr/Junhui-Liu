import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import argparse
import glob
import re
import torch
import numpy as np
from torch.utils.data import DataLoader

from src.datasets.trajectory_dataset import (
    MultiTrajectoryDataset,
    compute_normalization_stats,
    resolve_sample_stride,
)
from src.models.condition_encoder import ConditionEncoder
from src.models.conditional_unet1d import ConditionalUnet1D
from src.models.diffusion import GaussianDiffusion1D
from src.trainers.evaluation import rollout_evaluation
from src.trainers.engine import train_one_epoch
from src.trainers.scheduler import (
    build_beta_schedule,
    get_scheduler_cfg,
    validate_checkpoint_objective,
)
from src.utils.seed import set_seed
from src.utils.io import load_yaml, ensure_dir
from src.utils.logger import create_logger


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def use_optimized_actions_from_cfg(cfg):
    return bool(cfg.get("action_optimization", {}).get("enabled", False))


def set_optimized_action_usage(cfg, enabled):
    cfg.setdefault("action_optimization", {})["enabled"] = bool(enabled)


def target_mode_name(use_optimized_actions):
    return (
        "optimized_trajectory_delta_action"
        if use_optimized_actions
        else "raw_trajectory_delta_action"
    )


def load_training_trajectories(cfg):
    use_optimized_actions = use_optimized_actions_from_cfg(cfg)
    processed_dir = (
        cfg["paths"].get("optimized_action_data", cfg["paths"]["processed_data"])
        if use_optimized_actions
        else cfg["paths"]["processed_data"]
    )
    npz_files = sorted(glob.glob(os.path.join(processed_dir, "**", "*.npz"), recursive=True))

    if len(npz_files) == 0:
        raise FileNotFoundError(
            f"No processed .npz data found in {processed_dir}. "
            "Run preprocessing first."
        )

    trajectories = []

    for data_path in npz_files:
        with np.load(data_path) as data:
            if "force" not in data or "traj" not in data:
                raise KeyError(
                    f"{data_path} must contain 'force' and 'traj' arrays."
                )

            force = data["force"].astype(np.float32)
            traj = data["traj"].astype(np.float32)
            action = (
                data["action"].astype(np.float32)
                if "action" in data
                else None
            )

        if force.ndim != 2 or traj.ndim != 2:
            raise ValueError(
                f"{data_path} must contain 2D arrays, got "
                f"force {force.shape}, traj {traj.shape}."
            )

        if len(force) != len(traj):
            raise ValueError(
                f"{data_path} length mismatch: force has {len(force)} rows, "
                f"traj has {len(traj)} rows."
            )
        if use_optimized_actions and action is None:
            raise KeyError(
                f"{data_path} does not contain optimized 'action'. Run "
                "`python scripts/optimize_all_action_trajectories.py` first."
            )

        trajectories.append(
            {
                "path": data_path,
                "force": force,
                "traj": traj,
                "action": action,
            }
        )

    print(
        f"Training target mode: {target_mode_name(use_optimized_actions)} "
        f"(action_optimization.enabled={use_optimized_actions})"
    )
    print(f"Loaded {len(trajectories)} processed trajectory files from {processed_dir}:")
    for item in trajectories:
        print(
            f"  {os.path.basename(item['path'])}: "
            f"force {item['force'].shape}, traj {item['traj'].shape}"
        )

    return trajectories


def stats_to_checkpoint(normalization):
    checkpoint_stats = {}
    for key, value in normalization.items():
        if isinstance(value, np.ndarray):
            checkpoint_stats[key] = value.astype(np.float32).tolist()
        else:
            checkpoint_stats[key] = value
    return checkpoint_stats


def find_latest_checkpoint(checkpoint_dir):
    """Return the checkpoint with the largest epoch number."""
    candidates = []
    for path in glob.glob(os.path.join(checkpoint_dir, "epoch_*.pt")):
        match = re.fullmatch(r"epoch_(\d+)\.pt", os.path.basename(path))
        if match:
            candidates.append((int(match.group(1)), path))

    if not candidates:
        raise FileNotFoundError(
            f"No epoch_*.pt checkpoints found in {checkpoint_dir}."
        )

    return max(candidates, key=lambda item: item[0])[1]


def stats_from_checkpoint(checkpoint):
    if "normalization" not in checkpoint:
        raise KeyError("Checkpoint does not contain normalization statistics.")

    normalization = {}
    for key, value in checkpoint["normalization"].items():
        normalization[key] = (
            np.asarray(value, dtype=np.float32)
            if isinstance(value, list)
            else value
        )
    return normalization


def main(resume_checkpoint=None, additional_epochs=None, use_optimized_actions=None):
    if resume_checkpoint is not None and (
        additional_epochs is None or additional_epochs <= 0
    ):
        raise ValueError(
            "additional_epochs must be a positive integer when resuming."
        )

    cfg = load_yaml("configs/default.yaml")
    if use_optimized_actions is not None:
        set_optimized_action_usage(cfg, use_optimized_actions)

    set_seed(cfg["project"]["seed"])

    device = cfg["train"]["device"]

    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Use CPU instead.")
        device = "cpu"

    print(f"Using device: {device}")

    ensure_dir(cfg["paths"]["checkpoints"])
    ensure_dir(cfg["paths"]["logs"])
    ensure_dir(cfg["paths"]["figures"])
    ensure_dir(cfg["paths"]["eval"])

    checkpoint = None
    start_epoch = 0
    if resume_checkpoint is not None:
        checkpoint = torch.load(
            resume_checkpoint,
            map_location=device,
            weights_only=False,
        )
        validate_checkpoint_objective(checkpoint)
        start_epoch = int(checkpoint["epoch"])
        print(f"Resuming from checkpoint: {resume_checkpoint}")
        print(f"Checkpoint epoch: {start_epoch}")

    hist_len = cfg["data"]["hist_len"]
    pred_len = cfg["data"]["pred_len"]
    sample_stride = resolve_sample_stride(
        cfg["data"].get("sample_interval_ms", 10),
        cfg["data"].get("source_interval_ms", 10),
    )
    force_dim = cfg["data"]["force_dim"]
    traj_dim = cfg["data"]["traj_dim"]
    raw_force_dim = cfg["data"].get("raw_force_dim", force_dim)
    raw_traj_dim = cfg["data"].get("raw_traj_dim", traj_dim)
    axis_mode = cfg["data"].get("axis_mode", "joint_xy")
    use_optimized_actions = use_optimized_actions_from_cfg(cfg)

    trajectories = load_training_trajectories(cfg)

    for item in trajectories:
        if item["force"].shape[-1] != raw_force_dim:
            raise ValueError(
                f"{item['path']}: expected raw force dimension {raw_force_dim}, "
                f"got {item['force'].shape[-1]}"
            )

        if item["traj"].shape[-1] != raw_traj_dim:
            raise ValueError(
                f"{item['path']}: expected raw trajectory/state dimension {raw_traj_dim}, "
                f"got {item['traj'].shape[-1]}"
            )

    if checkpoint is None:
        normalization = compute_normalization_stats(
            trajectories,
            hist_len=hist_len,
            pred_len=pred_len,
            sample_stride=sample_stride,
        )
    else:
        normalization = stats_from_checkpoint(checkpoint)
    print("Normalization stats used by training:")
    print(f"  force mode: {normalization['force_mode']}")
    print(f"  force mean (recorded, not subtracted): {normalization['force_mean']}")
    print(f"  force std : {normalization['force_std']}")
    print(f"  delta force mode: {normalization['delta_force_mode']}")
    print(f"  delta force mean (recorded, not subtracted): {normalization['delta_force_mean']}")
    print(f"  delta force std : {normalization['delta_force_std']}")
    print(f"  traj mode : {normalization['traj_mode']}")
    print(f"  traj delta mean (recorded, not subtracted): {normalization['traj_mean']}")
    print(f"  traj delta std : {normalization['traj_std']}")
    print(f"  delta-delta traj mode : {normalization['delta_delta_traj_mode']}")
    print(f"  delta-delta traj mean (recorded, not subtracted): {normalization['delta_delta_traj_mean']}")
    print(f"  delta-delta traj std : {normalization['delta_delta_traj_std']}")
    print(f"  action mode: {normalization['action_mode']}")
    action_label = "optimized action" if use_optimized_actions else "raw action"
    print(f"  {action_label} mean: {normalization['action_mean']}")
    print(f"  {action_label} std : {normalization['action_std']}")

    dataset = MultiTrajectoryDataset(
        trajectories=trajectories,
        hist_len=hist_len,
        pred_len=pred_len,
        normalization=normalization,
        axis_mode=axis_mode,
        axis_dim=raw_traj_dim,
        sample_stride=sample_stride,
    )

    print(
        f"Dataset samples: {len(dataset):,} "
        f"(hist_len={hist_len}, pred_len={pred_len}, "
        f"sample_interval_ms={cfg['data'].get('sample_interval_ms', 10)})"
    )

    dataloader = DataLoader(
        dataset,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        drop_last=True,
        pin_memory=(device == "cuda")
    )

    eval_dataloader = DataLoader(
        dataset,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        drop_last=False,
        pin_memory=(device == "cuda")
    )

    tcn_feature_dim = cfg["model"].get("tcn_feature_dim", 32)
    reduced_feature_dim = cfg["model"].get("reduced_feature_dim", 320)
    global_cond_dim = cfg["model"].get("condition_dim", 1280)
    print(f"Global condition dim: {global_cond_dim}")
    print("Condition input mode: force + delta-force simple TCN")
    print(f"TCN feature dim: {tcn_feature_dim}")
    print(f"Reduced feature dim: {reduced_feature_dim}")

    condition_encoder = ConditionEncoder(
        force_dim=force_dim,
        traj_dim=traj_dim,
        tcn_feature_dim=tcn_feature_dim,
        reduced_feature_dim=reduced_feature_dim,
        condition_dim=global_cond_dim,
        hist_len=hist_len,
        pred_len=pred_len,
    ).to(device)

    denoiser = ConditionalUnet1D(
        input_dim=traj_dim,
        local_cond_dim=None,
        global_cond_dim=global_cond_dim,
        diffusion_step_embed_dim=cfg["model"]["unet"]["diffusion_step_embed_dim"],
        down_dims=cfg["model"]["unet"]["down_dims"],
        kernel_size=cfg["model"]["unet"]["kernel_size"],
        n_groups=cfg["model"]["unet"]["n_groups"],
        cond_predict_scale=cfg["model"]["unet"]["cond_predict_scale"]
    ).to(device)

    scheduler_cfg = get_scheduler_cfg(cfg)
    betas = build_beta_schedule(scheduler_cfg)

    diffusion = GaussianDiffusion1D(
        denoiser=denoiser,
        betas=betas,
        prediction_type=scheduler_cfg.get("prediction_type", "x0"),
        loss_type=scheduler_cfg.get("loss_type", "x0_mse"),
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(condition_encoder.parameters()) + list(diffusion.parameters()),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"]
    )

    if checkpoint is not None:
        condition_encoder.load_state_dict(checkpoint["condition_encoder"])
        diffusion.load_state_dict(checkpoint["diffusion"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        print("Restored condition encoder, diffusion, and optimizer states.")

    print(f"Condition encoder parameters: {count_parameters(condition_encoder):,}")
    print(f"Conditional U-Net parameters: {count_parameters(denoiser):,}")

    writer = create_logger(cfg["paths"]["logs"])

    if checkpoint is None:
        end_epoch = cfg["train"]["epochs"]
    else:
        end_epoch = start_epoch + additional_epochs

    for epoch in range(start_epoch, end_epoch):
        loss = train_one_epoch(
            condition_encoder=condition_encoder,
            diffusion=diffusion,
            dataloader=dataloader,
            optimizer=optimizer,
            device=device,
            writer=writer,
            epoch=epoch,
            fusion_log_every=cfg["train"].get("fusion_log_every", 50),
        )

        print(f"Epoch [{epoch + 1}/{end_epoch}] Loss: {loss:.6f}")
        writer.add_scalar("train/loss", loss, epoch + 1)

        if (epoch + 1) % cfg["eval"]["eval_every"] == 0:
            metrics = rollout_evaluation(
                condition_encoder=condition_encoder,
                diffusion=diffusion,
                dataloader=eval_dataloader,
                device=device,
                normalization=normalization,
                cfg=cfg,
                epoch=epoch + 1,
                output_dir=cfg["paths"]["eval"],
                save_outputs=False,
                save_plots=False,
            )
            print(
                f"Rollout Eval [{epoch + 1}] "
                f"ADE: {metrics['ade']:.6f} mm FDE: {metrics['fde']:.6f} mm"
            )
            writer.add_scalar("eval/ADE_mm", metrics["ade"], epoch + 1)
            writer.add_scalar("eval/FDE_mm", metrics["fde"], epoch + 1)

        if (epoch + 1) % cfg["train"]["save_every"] == 0:
            ckpt_path = os.path.join(
                cfg["paths"]["checkpoints"],
                f"epoch_{epoch + 1}.pt"
            )

            torch.save(
                {
                    "epoch": epoch + 1,
                    "condition_encoder": condition_encoder.state_dict(),
                    "diffusion": diffusion.state_dict(),
                    "denoiser": denoiser.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg,
                    "global_cond_dim": global_cond_dim,
                    "global_cond_mode": "direct",
                    "target_mode": target_mode_name(use_optimized_actions),
                    "action_optimization": cfg.get("action_optimization", {}),
                    "normalization_mode": "std_scale_only_no_mean",
                    "force_input_mode": "force_value",
                    "trajectory_input_mode": "none",
                    "delta_force_input_mode": "force_delta_to_previous",
                    "axis_mode": axis_mode,
                    "model_force_dim": force_dim,
                    "model_traj_dim": traj_dim,
                    "raw_force_dim": raw_force_dim,
                    "raw_traj_dim": raw_traj_dim,
                    "source_interval_ms": cfg["data"].get("source_interval_ms", 10),
                    "sample_interval_ms": cfg["data"].get("sample_interval_ms", 10),
                    "sample_stride": sample_stride,
                    "condition_step_dim": global_cond_dim,
                    "tcn_feature_dim": tcn_feature_dim,
                    "reduced_feature_dim": reduced_feature_dim,
                    "condition_encoder_mode": (
                        f"{axis_mode}_"
                        f"force_delta_force{2 * force_dim}_"
                        f"simple_tcn{tcn_feature_dim}_"
                        f"flatten{hist_len * tcn_feature_dim}_"
                        f"global{global_cond_dim}"
                    ),
                    "scheduler": scheduler_cfg,
                    "normalization": stats_to_checkpoint(normalization),
                },
                ckpt_path
            )

            print(f"Saved checkpoint: {ckpt_path}")

    writer.close()


def train_from_latest_checkpoint(additional_epochs, checkpoint_dir=None, use_optimized_actions=None):
    """Continue training from the numerically latest epoch checkpoint."""
    cfg = load_yaml("configs/default.yaml")
    checkpoint_dir = checkpoint_dir or cfg["paths"]["checkpoints"]
    latest_checkpoint = find_latest_checkpoint(checkpoint_dir)
    main(
        resume_checkpoint=latest_checkpoint,
        additional_epochs=additional_epochs,
        use_optimized_actions=use_optimized_actions,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume-latest",
        action="store_true",
        help="Continue training from the latest epoch_*.pt checkpoint.",
    )
    parser.add_argument(
        "--additional-epochs",
        type=int,
        default=None,
        help="Number of extra epochs to train when --resume-latest is used.",
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--use-optimized-actions",
        action="store_true",
        help="Train on action=np.diff(optimized_traj), overriding config.",
    )
    target_group.add_argument(
        "--use-raw-actions",
        action="store_true",
        help="Train on action=np.diff(raw measured traj), overriding config.",
    )
    args = parser.parse_args()
    use_optimized_actions = None
    if args.use_optimized_actions:
        use_optimized_actions = True
    elif args.use_raw_actions:
        use_optimized_actions = False

    if args.resume_latest:
        if args.additional_epochs is None or args.additional_epochs <= 0:
            parser.error(
                "--resume-latest requires a positive --additional-epochs"
            )
        train_from_latest_checkpoint(args.additional_epochs, use_optimized_actions=use_optimized_actions)
    else:
        if args.additional_epochs is not None:
            parser.error("--additional-epochs requires --resume-latest")
        main(use_optimized_actions=use_optimized_actions)
