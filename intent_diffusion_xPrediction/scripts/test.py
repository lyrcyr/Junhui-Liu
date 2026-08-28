import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.trajectory_dataset import (
    MultiTrajectoryDataset,
    compute_normalization_stats,
    denormalize_action,
    normalize_action,
    resolve_sample_stride,
)
from src.models.condition_encoder import ConditionEncoder
from src.models.conditional_unet1d import ConditionalUnet1D
from src.models.diffusion import GaussianDiffusion1D
from src.trainers.scheduler import build_beta_schedule, get_scheduler_cfg
from src.utils.io import load_yaml


def main():
    cfg = load_yaml("configs/default.yaml")

    batch_size = 4
    hist_len = cfg["data"]["hist_len"]
    pred_len = cfg["data"]["pred_len"]
    sample_stride = resolve_sample_stride(
        cfg["data"].get("sample_interval_ms", 10),
        cfg["data"].get("source_interval_ms", 10),
    )
    total_len = max(120, (hist_len + pred_len + 1) * 4)
    force_dim = cfg["data"]["force_dim"]
    traj_dim = cfg["data"]["traj_dim"]
    raw_force_dim = cfg["data"].get("raw_force_dim", force_dim)
    raw_traj_dim = cfg["data"].get("raw_traj_dim", traj_dim)
    tcn_feature_dim = cfg["model"].get("tcn_feature_dim", 32)
    reduced_feature_dim = cfg["model"].get("reduced_feature_dim", 320)
    global_cond_dim = cfg["model"].get("condition_dim", 1280)

    force = np.random.randn(total_len, raw_force_dim).astype(np.float32)
    traj_noise = np.random.randn(total_len, raw_traj_dim).astype(np.float32) * 0.02
    traj = np.cumsum(traj_noise, axis=0).astype(np.float32)

    trajectories = [{"force": force, "traj": traj}]
    normalization = compute_normalization_stats(
        trajectories,
        hist_len=hist_len,
        pred_len=pred_len,
        sample_stride=sample_stride,
    )
    dataset = MultiTrajectoryDataset(
        trajectories=trajectories,
        hist_len=hist_len,
        pred_len=pred_len,
        normalization=normalization,
        axis_mode=cfg["data"].get("axis_mode", "joint_xy"),
        axis_dim=raw_traj_dim,
        sample_stride=sample_stride,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, drop_last=True)
    batch = next(iter(dataloader))

    condition_encoder = ConditionEncoder(
        force_dim=force_dim,
        traj_dim=traj_dim,
        tcn_feature_dim=tcn_feature_dim,
        reduced_feature_dim=reduced_feature_dim,
        condition_dim=global_cond_dim,
        hist_len=hist_len,
        pred_len=cfg["data"]["pred_len"],
    )

    denoiser = ConditionalUnet1D(
        input_dim=traj_dim,
        global_cond_dim=global_cond_dim,
        diffusion_step_embed_dim=cfg["model"]["unet"]["diffusion_step_embed_dim"],
        down_dims=cfg["model"]["unet"]["down_dims"],
        kernel_size=cfg["model"]["unet"]["kernel_size"],
        n_groups=cfg["model"]["unet"]["n_groups"],
        cond_predict_scale=cfg["model"]["unet"]["cond_predict_scale"]
    )

    scheduler_cfg = get_scheduler_cfg(cfg)
    betas = build_beta_schedule(scheduler_cfg)
    diffusion = GaussianDiffusion1D(
        denoiser=denoiser,
        betas=betas,
        prediction_type=scheduler_cfg.get("prediction_type", "x0"),
        loss_type=scheduler_cfg.get("loss_type", "x0_mse"),
    )

    c = condition_encoder(
        batch["force_hist"],
        batch["delta_force_hist"]
    )
    t = torch.randint(0, diffusion.timesteps, (batch_size,))
    loss = diffusion.p_losses(batch["traj_future"], c, t)
    loss.backward()

    sample = diffusion.sample(c, horizon=pred_len, traj_dim=traj_dim)

    assert c.shape == (batch_size, global_cond_dim)
    assert sample.shape == (batch_size, pred_len, traj_dim)
    assert batch["force_hist"].shape == (batch_size, hist_len, force_dim)
    assert batch["delta_force_hist"].shape == (batch_size, hist_len, force_dim)
    assert batch["traj_hist"].shape == (batch_size, hist_len, traj_dim)
    assert batch["delta_delta_traj_hist"].shape == (batch_size, hist_len, traj_dim)
    assert batch["traj_future"].shape == (batch_size, pred_len, traj_dim)
    restored_future = denormalize_action(
        batch["traj_future"].numpy(),
        normalization,
    )
    assert np.isfinite(restored_future).all()
    raw_action = np.linspace(
        1.0,
        float(traj_dim),
        num=traj_dim,
        dtype=np.float32,
    )[None]
    normalized_action = normalize_action(raw_action, normalization)
    expected_action = raw_action / normalization["action_std"]
    assert np.allclose(normalized_action, expected_action)
    assert np.allclose(
        denormalize_action(normalized_action, normalization),
        raw_action,
    )
    assert all(
        normalization[f"{name}_mode"] == "gaussian"
        for name in ["force", "delta_force", "traj", "delta_delta_traj", "action"]
    )

    print("Smoke test passed.")
    print("condition:", tuple(c.shape))
    print("sample:", tuple(sample.shape))
    print("loss:", float(loss.detach()))


if __name__ == "__main__":
    main()
