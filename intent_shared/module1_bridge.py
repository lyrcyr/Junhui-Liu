import os
import sys

import numpy as np
import torch


WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODULE1_ROOT = os.path.join(WORKSPACE_ROOT, "intent_diffusion_xPrediction")

if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from intent_diffusion_xPrediction.src.datasets.trajectory_dataset import denormalize_action  # noqa: E402
from intent_diffusion_xPrediction.src.models.condition_encoder import ConditionEncoder  # noqa: E402
from intent_diffusion_xPrediction.src.models.conditional_unet1d import ConditionalUnet1D  # noqa: E402
from intent_diffusion_xPrediction.src.models.diffusion import GaussianDiffusion1D  # noqa: E402
from intent_diffusion_xPrediction.src.models.tcn import TemporalBlock  # noqa: E402
from intent_diffusion_xPrediction.src.trainers.scheduler import (  # noqa: E402
    build_beta_schedule,
    build_ddim_timesteps,
    get_scheduler_cfg,
    validate_checkpoint_objective,
)
from intent_diffusion_xPrediction.src.utils.io import ensure_dir, load_yaml  # noqa: E402
from intent_diffusion_xPrediction.src.utils.seed import set_seed  # noqa: E402


def encode_condition_with_sequence(condition_encoder, force, dforce):
    """Return module-one global condition and pre-flatten TCN sequence features."""
    sequence = torch.cat([force, dforce], dim=-1)
    feature_seq = condition_encoder.tcn(sequence.transpose(1, 2)).transpose(1, 2)
    feature_seq = condition_encoder.norm(feature_seq)
    global_cond = feature_seq.reshape(force.shape[0], -1)
    return global_cond, feature_seq


def build_module1_models(cfg, device):
    force_dim = cfg["data"]["force_dim"]
    traj_dim = cfg["data"]["traj_dim"]
    tcn_feature_dim = cfg["model"].get("tcn_feature_dim", 32)
    reduced_feature_dim = cfg["model"].get("reduced_feature_dim", 320)
    global_cond_dim = cfg["model"].get("condition_dim", 1280)

    condition_encoder = ConditionEncoder(
        force_dim=force_dim,
        traj_dim=traj_dim,
        tcn_feature_dim=tcn_feature_dim,
        reduced_feature_dim=reduced_feature_dim,
        condition_dim=global_cond_dim,
        hist_len=cfg["data"]["hist_len"],
        pred_len=cfg["data"]["pred_len"],
    ).to(device)

    denoiser = ConditionalUnet1D(
        input_dim=traj_dim,
        local_cond_dim=None,
        global_cond_dim=global_cond_dim,
        diffusion_step_embed_dim=cfg["model"]["unet"]["diffusion_step_embed_dim"],
        down_dims=cfg["model"]["unet"]["down_dims"],
        kernel_size=cfg["model"]["unet"]["kernel_size"],
        n_groups=cfg["model"]["unet"]["n_groups"],
        cond_predict_scale=cfg["model"]["unet"]["cond_predict_scale"],
    ).to(device)

    scheduler_cfg = get_scheduler_cfg(cfg)
    diffusion = GaussianDiffusion1D(
        denoiser=denoiser,
        betas=build_beta_schedule(scheduler_cfg),
        prediction_type=scheduler_cfg.get("prediction_type", "x0"),
        loss_type=scheduler_cfg.get("loss_type", "x0_mse"),
    ).to(device)
    return condition_encoder, diffusion


def load_module1_checkpoint(checkpoint_path, condition_encoder, diffusion, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    validate_checkpoint_objective(checkpoint)
    condition_encoder.load_state_dict(checkpoint["condition_encoder"])
    diffusion.load_state_dict(checkpoint["diffusion"])
    condition_encoder.eval()
    diffusion.eval()
    return checkpoint


def denormalize_module1_action(pred_delta_normalized, normalization):
    if torch.is_tensor(pred_delta_normalized):
        pred_np = pred_delta_normalized.detach().cpu().numpy()
        pred_m = denormalize_action(pred_np, normalization).astype(np.float32)
        return torch.as_tensor(
            pred_m,
            dtype=pred_delta_normalized.dtype,
            device=pred_delta_normalized.device,
        )
    return denormalize_action(pred_delta_normalized, normalization).astype(np.float32)


@torch.no_grad()
def ddim_sample(diffusion, condition, horizon, traj_dim, ddim_steps, eta=0.0):
    device = condition.device
    batch_size = condition.shape[0]
    time_steps = build_ddim_timesteps(diffusion.timesteps, ddim_steps, device)
    x = torch.randn(batch_size, horizon, traj_dim, device=device)
    global_cond = diffusion._build_global_cond(condition)

    for i, t_value in enumerate(time_steps):
        t = torch.full((batch_size,), int(t_value.item()), device=device, dtype=torch.long)
        pred_x0 = diffusion.denoiser(sample=x, timestep=t, global_cond=global_cond)
        alpha_t = diffusion.alpha_bars[t].view(-1, 1, 1)
        pred_noise = (
            x - torch.sqrt(alpha_t) * pred_x0
        ) / torch.sqrt(1.0 - alpha_t).clamp_min(1e-12)

        if i == len(time_steps) - 1:
            x = pred_x0
            continue

        prev_t_value = int(time_steps[i + 1].item())
        alpha_prev = diffusion.alpha_bars[
            torch.full((batch_size,), prev_t_value, device=device, dtype=torch.long)
        ].view(-1, 1, 1)
        sigma = eta * torch.sqrt(
            (1.0 - alpha_prev) / (1.0 - alpha_t) *
            (1.0 - alpha_t / alpha_prev)
        )
        direction = torch.sqrt(
            torch.clamp(1.0 - alpha_prev - sigma ** 2, min=0.0)
        ) * pred_noise
        noise = sigma * torch.randn_like(x) if eta > 0 else 0.0
        x = torch.sqrt(alpha_prev) * pred_x0 + direction + noise
    return x


@torch.no_grad()
def predict_module1_delta_m(
    condition_encoder,
    diffusion,
    force,
    dforce,
    normalization,
    pred_len,
    traj_dim,
    ddim_steps,
    eta=0.0,
):
    global_cond, feature_seq = encode_condition_with_sequence(condition_encoder, force, dforce)
    pred_normalized = ddim_sample(
        diffusion=diffusion,
        condition=global_cond,
        horizon=pred_len,
        traj_dim=traj_dim,
        ddim_steps=ddim_steps,
        eta=eta,
    )
    return feature_seq, denormalize_module1_action(pred_normalized, normalization)
