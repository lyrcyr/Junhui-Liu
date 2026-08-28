import argparse
import glob
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
import torch

from src.datasets.trajectory_dataset import (
    denormalize_action,
    normalize_delta_force,
    normalize_force,
    resolve_sample_stride,
    to_previous_delta,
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
from src.utils.io import ensure_dir, load_yaml


POSITION_SCALE = 1000.0
POSITION_UNIT = "mm"


def find_latest_checkpoint(checkpoint_dir):
    ckpt_files = glob.glob(os.path.join(checkpoint_dir, "epoch_*.pt"))
    if len(ckpt_files) == 0:
        raise FileNotFoundError(
            f"No checkpoint found in {checkpoint_dir}. "
            "Train the model first."
        )

    return max(ckpt_files, key=os.path.getmtime)


def build_models(cfg, device):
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

    return condition_encoder, diffusion


def load_checkpoint(checkpoint_path, condition_encoder, diffusion, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )
    validate_checkpoint_objective(checkpoint)
    checkpoint_condition_step_dim = checkpoint.get("condition_step_dim")
    expected_condition_step_dim = condition_encoder.condition_dim
    if (
        checkpoint_condition_step_dim is not None
        and checkpoint_condition_step_dim != expected_condition_step_dim
    ):
        raise RuntimeError(
            f"Checkpoint condition_step_dim={checkpoint_condition_step_dim}, "
            f"but current model expects {expected_condition_step_dim}. "
            "Retrain with the current config and scripts/train.py."
        )

    try:
        condition_encoder.load_state_dict(checkpoint["condition_encoder"])
    except RuntimeError as exc:
        raise RuntimeError(
            "Checkpoint condition encoder shape does not match the current "
            "force-feature-plus-raw-position setting. Retrain with the updated "
            "scripts/train.py."
        ) from exc
    expected_global_cond_dim = diffusion.denoiser.global_cond_dim
    checkpoint_global_cond_dim = checkpoint.get("global_cond_dim")
    if (
        checkpoint_global_cond_dim is not None
        and checkpoint_global_cond_dim != expected_global_cond_dim
    ):
        raise RuntimeError(
            f"Checkpoint global_cond_dim={checkpoint_global_cond_dim}, "
            f"but current model expects {expected_global_cond_dim}. "
            "Retrain with the current config and scripts/train.py."
        )

    try:
        diffusion.load_state_dict(checkpoint["diffusion"])
    except RuntimeError as exc:
        raise RuntimeError(
            "Checkpoint model shape does not match the current concatenated "
            "global condition setting. Retrain with the updated scripts/train.py."
        ) from exc
    condition_encoder.eval()
    diffusion.eval()
    return checkpoint


def load_normalization_from_checkpoint(checkpoint):
    if "normalization" not in checkpoint:
        raise KeyError(
            "This checkpoint does not contain normalization stats. "
            "Retrain with the updated scripts/train.py before DDIM inference."
        )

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
        if key not in checkpoint["normalization"]:
            raise KeyError(f"Checkpoint normalization is missing '{key}'.")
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


def load_history_window(cfg, data_path=None, start_index=0):
    if data_path is None:
        npz_files = sorted(
            glob.glob(os.path.join(cfg["paths"]["processed_data"], "**", "*.npz"), recursive=True)
        )
        if len(npz_files) == 0:
            raise FileNotFoundError(
                f"No .npz files found in {cfg['paths']['processed_data']}."
            )
        data_path = npz_files[0]

    with np.load(data_path) as data:
        force = data["force"].astype(np.float32)
        traj = data["traj"].astype(np.float32)

    sample_stride = resolve_sample_stride(
        cfg["data"].get("sample_interval_ms", 10),
        cfg["data"].get("source_interval_ms", 10),
    )
    if sample_stride > 1:
        force = force[::sample_stride]
        traj = traj[::sample_stride]

    hist_len = cfg["data"]["hist_len"]
    pred_len = cfg["data"]["pred_len"]
    end_index = start_index + hist_len

    if start_index < 0 or end_index + pred_len > len(force):
        raise ValueError(
            f"Invalid start_index={start_index}. Need at least "
            f"hist_len + pred_len = {hist_len + pred_len} rows, "
            f"but file has {len(force)} rows."
        )

    force_delta = to_previous_delta(force)
    traj_delta = to_previous_delta(traj)
    traj_delta_delta = to_previous_delta(traj_delta)

    force_hist = force[start_index:end_index]
    delta_force_hist = force_delta[start_index:end_index]
    traj_hist = traj_delta[start_index:end_index]
    delta_delta_traj_hist = traj_delta_delta[start_index:end_index]
    current_real = traj[end_index - 1:end_index]
    traj_future_gt = traj[end_index:end_index + pred_len]

    return (
        data_path,
        force_hist,
        traj_hist,
        delta_force_hist,
        delta_delta_traj_hist,
        current_real,
        traj_future_gt
    )


def synchronize_if_needed(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def coordinate_header(dim):
    names = ["x", "y", "z", "rx", "ry", "rz"]
    if dim <= len(names):
        return ",".join(names[:dim])
    return ",".join(f"dim_{index}" for index in range(dim))


@torch.no_grad()
def benchmark_ddim(
    condition_encoder,
    diffusion,
    force_hist,
    traj_hist,
    delta_force_hist,
    delta_delta_traj_hist,
    current_real,
    cfg,
    device,
    ddim_steps,
    eta,
    repeats,
    warmup,
    normalization
):
    force_hist = normalize_force(force_hist, normalization).astype(np.float32)
    delta_force_hist = normalize_delta_force(delta_force_hist, normalization).astype(np.float32)

    force_tensor = torch.from_numpy(force_hist[None]).to(device)
    delta_force_tensor = torch.from_numpy(delta_force_hist[None]).to(device)
    condition = condition_encoder(
        force_tensor,
        delta_force_tensor
    )

    for _ in range(warmup):
        _ = ddim_sample(
            diffusion=diffusion,
            condition=condition,
            horizon=cfg["data"]["pred_len"],
            traj_dim=cfg["data"]["traj_dim"],
            ddim_steps=ddim_steps,
            eta=eta
        )
    synchronize_if_needed(device)

    elapsed_ms = []
    last_sample = None

    for _ in range(repeats):
        start = time.perf_counter()
        last_sample = ddim_sample(
            diffusion=diffusion,
            condition=condition,
            horizon=cfg["data"]["pred_len"],
            traj_dim=cfg["data"]["traj_dim"],
            ddim_steps=ddim_steps,
            eta=eta
        )
        synchronize_if_needed(device)
        elapsed_ms.append((time.perf_counter() - start) * 1000.0)

    prediction_normalized = last_sample[0].detach().cpu().numpy()
    prediction_delta = denormalize_action(
        prediction_normalized,
        normalization
    ).astype(np.float32)
    prediction = current_real + np.cumsum(prediction_delta, axis=0)

    return prediction, elapsed_ms


def main():
    parser = argparse.ArgumentParser(description="DDIM inference for trajectory diffusion.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data", default=None, help="Path to one processed .npz file.")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--ddim-steps", type=int, default=None)
    parser.add_argument("--eta", type=float, default=None)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", default="outputs/ddim/ddim_prediction.npy")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    scheduler_cfg = get_scheduler_cfg(cfg)
    if args.ddim_steps is None:
        args.ddim_steps = int(scheduler_cfg["ddim_steps"])
    if args.eta is None:
        args.eta = float(scheduler_cfg.get("ddim_eta", 0.0))
    device_name = cfg["train"]["device"]
    if device_name == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Use CPU instead.")
        device_name = "cpu"
    device = torch.device(device_name)

    checkpoint_path = args.checkpoint or find_latest_checkpoint(cfg["paths"]["checkpoints"])

    condition_encoder, diffusion = build_models(cfg, device)
    checkpoint = load_checkpoint(checkpoint_path, condition_encoder, diffusion, device)
    normalization = load_normalization_from_checkpoint(checkpoint)

    (
        data_path,
        force_hist,
        traj_hist,
        delta_force_hist,
        delta_delta_traj_hist,
        current_real,
        traj_future_gt
    ) = load_history_window(
        cfg=cfg,
        data_path=args.data,
        start_index=args.start_index
    )

    prediction, elapsed_ms = benchmark_ddim(
        condition_encoder=condition_encoder,
        diffusion=diffusion,
        force_hist=force_hist,
        traj_hist=traj_hist,
        delta_force_hist=delta_force_hist,
        delta_delta_traj_hist=delta_delta_traj_hist,
        current_real=current_real,
        cfg=cfg,
        device=device,
        ddim_steps=args.ddim_steps,
        eta=args.eta,
        repeats=args.repeats,
        warmup=args.warmup,
        normalization=normalization
    )

    ensure_dir(os.path.dirname(args.output))
    np.save(args.output, prediction)
    np.savetxt(
        args.output.replace(".npy", ".csv"),
        prediction,
        delimiter=",",
        header=coordinate_header(prediction.shape[-1]),
        comments=""
    )

    mse_mm2 = float(np.mean(((prediction - traj_future_gt) * POSITION_SCALE) ** 2))
    mean_ms = float(np.mean(elapsed_ms))
    p50_ms = float(np.percentile(elapsed_ms, 50))
    p95_ms = float(np.percentile(elapsed_ms, 95))

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Data: {data_path}")
    print(f"History start index: {args.start_index}")
    print(f"Force-delta normalization: {normalization['force_mode']}")
    print(f"Trajectory normalization: {normalization['traj_mode']}")
    print(f"Trajectory delta mean: {normalization['traj_mean']}")
    print(f"Trajectory delta std: {normalization['traj_std']}")
    print(f"DDIM steps: {args.ddim_steps}, eta: {args.eta}")
    print(f"Prediction shape: {prediction.shape}")
    print(f"Saved prediction: {args.output}")
    print(f"Saved prediction CSV: {args.output.replace('.npy', '.csv')}")
    print(f"MSE against file future segment: {mse_mm2:.6f} {POSITION_UNIT}^2")
    print(f"Inference latency mean: {mean_ms:.2f} ms")
    print(f"Inference latency p50: {p50_ms:.2f} ms")
    print(f"Inference latency p95: {p95_ms:.2f} ms")


if __name__ == "__main__":
    main()
