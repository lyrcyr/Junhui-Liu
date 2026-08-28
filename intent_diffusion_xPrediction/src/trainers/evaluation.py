import csv
import json
import os

import numpy as np
import torch

from src.datasets.trajectory_dataset import denormalize_action
from src.trainers.scheduler import build_ddim_timesteps
from src.utils.io import ensure_dir


POSITION_SCALE = 1000.0
POSITION_UNIT = "mm"


def ade_fde(pred, target):
    distances = torch.linalg.norm((pred - target) * POSITION_SCALE, dim=-1)
    ade = distances.mean()
    fde = distances[:, -1].mean()
    return ade, fde


def save_action_comparison_plot(samples, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traj_dim = samples[0]["initial"].shape[-1]
    subplot_kwargs = {"projection": "3d"} if traj_dim >= 3 else {}
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 8),
        constrained_layout=True,
        subplot_kw=subplot_kwargs,
    )
    for index, (ax, sample) in enumerate(zip(axes.ravel(), samples), start=1):
        initial = sample["initial"]
        optimized = sample["optimized"]
        predicted = sample["predicted"]
        initial_plot = initial * POSITION_SCALE
        optimized_plot = optimized * POSITION_SCALE
        predicted_plot = predicted * POSITION_SCALE
        if traj_dim >= 3:
            ax.plot(
                initial_plot[:, 0], initial_plot[:, 1], initial_plot[:, 2], "o--",
                color="0.5", markersize=3, linewidth=1.2, label="initial action",
            )
            ax.plot(
                optimized_plot[:, 0], optimized_plot[:, 1], optimized_plot[:, 2], "o-",
                color="#059669", markersize=3, linewidth=1.8, label="optimized action",
            )
            ax.plot(
                predicted_plot[:, 0], predicted_plot[:, 1], predicted_plot[:, 2], "o-",
                color="#2563eb", markersize=3, linewidth=1.8, label="predicted action",
            )
            ax.set_zlabel(f"z ({POSITION_UNIT})")
        else:
            ax.plot(
                initial_plot[:, 0], initial_plot[:, 1], "o--",
                color="0.5", markersize=3, linewidth=1.2, label="initial action",
            )
            ax.plot(
                optimized_plot[:, 0], optimized_plot[:, 1], "o-",
                color="#059669", markersize=3, linewidth=1.8, label="optimized action",
            )
            ax.plot(
                predicted_plot[:, 0], predicted_plot[:, 1], "o-",
                color="#2563eb", markersize=3, linewidth=1.8, label="predicted action",
            )
            ax.axis("equal")
        ax.set_title(
            f"{index}. traj {sample['traj_id']}, t={sample['t']}"
            + (" (optimization skipped)" if sample["skipped"] else "")
        )
        ax.set_xlabel(f"x ({POSITION_UNIT})")
        ax.set_ylabel(f"y ({POSITION_UNIT})")
        ax.grid(True, alpha=0.25)
    axes.ravel()[0].legend(frameon=False)
    ensure_dir(os.path.dirname(output_path))
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


@torch.no_grad()
def ddim_sample(diffusion, condition, horizon, traj_dim, ddim_steps, eta=0.0):
    device = condition.device
    batch_size = condition.shape[0]
    time_steps = build_ddim_timesteps(diffusion.timesteps, ddim_steps, device)

    x = torch.randn(batch_size, horizon, traj_dim, device=device)
    global_cond = diffusion._build_global_cond(condition)

    for i, t_value in enumerate(time_steps):
        t = torch.full((batch_size,), int(t_value.item()), device=device, dtype=torch.long)
        pred_x0 = diffusion.denoiser(
            sample=x,
            timestep=t,
            global_cond=global_cond
        )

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
        direction = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma ** 2, min=0.0)) * pred_noise
        noise = sigma * torch.randn_like(x) if eta > 0 else 0.0
        x = torch.sqrt(alpha_prev) * pred_x0 + direction + noise

    return x


@torch.no_grad()
def rollout_evaluation(
    condition_encoder,
    diffusion,
    dataloader,
    device,
    normalization,
    cfg,
    epoch,
    output_dir,
    save_outputs=True,
    save_plots=True,
):
    condition_encoder.eval()
    diffusion.eval()

    scheduler_cfg = cfg["scheduler"]
    ddim_steps = int(scheduler_cfg["ddim_steps"])
    eta = float(scheduler_cfg.get("ddim_eta", 0.0))
    max_batches = int(cfg.get("eval", {}).get("max_batches", 0))

    ade_values = []
    fde_values = []
    rows = []
    rollout_payload = []
    plot_samples = []

    for batch_idx, batch in enumerate(dataloader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        force_hist = batch["force_hist"].to(device)
        delta_force_hist = batch["delta_force_hist"].to(device)
        initial_future_positions = batch["traj_future_raw"].to(device)
        optimized_future_positions = batch["traj_future_optimized_raw"].to(device)
        optimize_mask = torch.any(
            torch.abs(optimized_future_positions - initial_future_positions) > 1e-7,
            dim=(1, 2),
        )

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
            eta=eta
        )

        pred_np = pred.detach().cpu().numpy()
        current_real_np = dataloader.dataset.get_current_traj(
            batch["traj_id"].detach().cpu().numpy(),
            batch["t"].detach().cpu().numpy(),
            batch.get("axis").detach().cpu().numpy() if "axis" in batch else None
        )
        pred_delta_np = denormalize_action(pred_np, normalization).astype(np.float32)
        pred_real_np = current_real_np + np.cumsum(pred_delta_np, axis=1)
        initial_target_real_np = initial_future_positions.detach().cpu().numpy()
        target_real_np = optimized_future_positions.detach().cpu().numpy()

        pred_real = torch.from_numpy(pred_real_np)
        target_real = torch.from_numpy(target_real_np)
        ade, fde = ade_fde(pred_real, target_real)

        ade_values.append(float(ade))
        fde_values.append(float(fde))
        rows.append(
            {
                "epoch": epoch,
                "batch": batch_idx,
                "ade": float(ade),
                "fde": float(fde),
                "unit": POSITION_UNIT,
                "ddim_steps": ddim_steps,
                "ddim_eta": eta,
            }
        )

        if batch_idx == 0 and save_plots:
            plot_samples = [
                {
                    "traj_id": int(batch["traj_id"][i]),
                    "t": int(batch["t"][i]),
                    "initial": initial_target_real_np[i],
                    "optimized": target_real_np[i],
                    "predicted": pred_real_np[i],
                    "skipped": not bool(optimize_mask[i]),
                }
                for i in range(min(6, pred_real_np.shape[0]))
            ]
        if (
            batch_idx == 0
            and save_outputs
            and cfg.get("eval", {}).get("save_rollouts", True)
        ):
            rollout_payload = [
                {
                    "traj_id": int(batch["traj_id"][i]),
                    "t": int(batch["t"][i]),
                    "pred": pred_real_np[i].tolist(),
                    "initial": initial_target_real_np[i].tolist(),
                    "optimized": target_real_np[i].tolist(),
                    "target": target_real_np[i].tolist(),
                }
                for i in range(min(8, pred_real_np.shape[0]))
            ]

    metrics = {
        "epoch": epoch,
        "ade": float(np.mean(ade_values)),
        "fde": float(np.mean(fde_values)),
        "unit": POSITION_UNIT,
        "num_batches": len(rows),
        "ddim_steps": ddim_steps,
        "ddim_eta": eta,
    }

    if save_outputs:
        ensure_dir(output_dir)
        csv_path = os.path.join(output_dir, "rollout_metrics.csv")
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["epoch", "batch", "ade", "fde", "unit", "ddim_steps", "ddim_eta"]
            )
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

        summary_path = os.path.join(output_dir, f"epoch_{epoch:04d}_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        if rollout_payload:
            rollout_path = os.path.join(output_dir, f"epoch_{epoch:04d}_rollouts.json")
            with open(rollout_path, "w", encoding="utf-8") as f:
                json.dump(rollout_payload, f, indent=2)

    if save_plots and plot_samples:
        figure_dir = cfg.get("paths", {}).get("figures", output_dir)
        save_action_comparison_plot(
            plot_samples,
            os.path.join(
                figure_dir,
                f"epoch_{epoch:04d}_action_comparison.png",
            ),
        )

    condition_encoder.train()
    diffusion.train()
    return metrics
