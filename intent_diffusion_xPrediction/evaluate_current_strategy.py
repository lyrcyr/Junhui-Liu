import argparse
import csv
import glob
import json
import os
import re
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.eval_ddim_steps import (
    build_dataset,
    build_models,
    load_checkpoint,
    load_normalization,
)
from src.datasets.trajectory_dataset import (
    MultiTrajectoryDataset,
    denormalize_action,
    denormalize_delta_force,
    denormalize_delta_delta_traj,
    denormalize_traj,
    normalize_delta_force,
    normalize_force,
    normalize_traj,
    resolve_sample_stride,
)
from src.trainers.evaluation import POSITION_SCALE, POSITION_UNIT, ddim_sample
from src.utils.seed import set_seed


def find_latest_checkpoint(checkpoint_dir):
    paths = glob.glob(os.path.join(checkpoint_dir, "epoch_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No epoch_*.pt checkpoints found in {checkpoint_dir}.")

    def key(path):
        match = re.search(r"epoch_(\d+)\.pt$", os.path.basename(path))
        epoch = int(match.group(1)) if match else -1
        return os.path.getmtime(path), epoch

    return max(paths, key=key)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def trajectory_smoothness(trajectory):
    """Mean squared discrete second difference, matching trajectory optimization."""
    second_difference = np.diff(trajectory * POSITION_SCALE, n=2, axis=0)
    return float(np.mean(np.square(second_difference)))


def setup_cuda_performance(device):
    if device.type != "cuda":
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def recover_rollout(pred, target, batch, dataset, normalization):
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    current_real = dataset.get_current_traj(
        batch["traj_id"].detach().cpu().numpy(),
        batch["t"].detach().cpu().numpy(),
        batch.get("axis").detach().cpu().numpy() if "axis" in batch else None,
    )

    pred_delta = denormalize_action(pred_np, normalization).astype(np.float32)
    target_delta = denormalize_action(target_np, normalization).astype(np.float32)
    pred_real = current_real + np.cumsum(pred_delta, axis=1)
    target_real = current_real + np.cumsum(target_delta, axis=1)
    return pred_real, target_real


def denormalize_force(array, normalization):
    if normalization.get("force_mode") == "linear":
        return (array + 1.0) * 0.5 * (
            normalization["force_max"] - normalization["force_min"]
        ) + normalization["force_min"]
    return array * normalization["force_std"]


def make_single_batch(sample):
    batch = {}
    for key, value in sample.items():
        if torch.is_tensor(value):
            batch[key] = value.unsqueeze(0)
        else:
            batch[key] = torch.tensor([value])
    return batch


def get_raw_window(dataset, traj_id, t, hist_len, pred_len):
    traj_raw = dataset.trajectories[int(traj_id)]["traj_raw"]
    hist = traj_raw[int(t) - hist_len + 1:int(t) + 1]
    future = traj_raw[int(t) + 1:int(t) + 1 + pred_len]
    return hist.astype(np.float32), future.astype(np.float32)


def get_future_force_window(dataset, traj_id, t, pred_len):
    force_raw = dataset.trajectories[int(traj_id)]["force_raw"]
    future_force = force_raw[int(t) + 1:int(t) + 1 + pred_len]
    return future_force.astype(np.float32)


def get_input_force_window(dataset, traj_id, t, hist_len):
    force_raw = dataset.trajectories[int(traj_id)]["force_raw"]
    hist_force = force_raw[int(t) - hist_len + 1:int(t) + 1]
    return hist_force.astype(np.float32)


def parse_time_s(value):
    if ":" not in value:
        return float(value)
    seconds, millis = value.split(":", 1)
    return float(seconds) + float(millis) / 1000.0


def unique_monotonic(time_s, *arrays):
    order = np.argsort(time_s, kind="stable")
    sorted_time = time_s[order]
    keep_sorted = np.concatenate(([True], np.diff(sorted_time) > 0.0))
    keep_order = order[keep_sorted]
    return (time_s[keep_order],) + tuple(array[keep_order] for array in arrays)


def resample_array(time_s, array, target_time):
    columns = [
        np.interp(target_time, time_s, array[:, axis])
        for axis in range(array.shape[1])
    ]
    return np.stack(columns, axis=1)


def make_target_time(time_s, sample_rate_hz):
    dt = 1.0 / float(sample_rate_hz)
    return np.arange(time_s[0], time_s[-1] + dt * 0.5, dt, dtype=np.float64)


def load_admittance_segment(path):
    with open(path, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")

    required = [
        "time_s_ms",
        "tcp_x_m",
        "tcp_y_m",
        "tcp_z_m",
        "control_fx_N",
        "control_fy_N",
        "control_fz_N",
    ]
    missing = [name for name in required if name not in rows[0]]
    if missing:
        raise KeyError(f"{path} missing required columns: {missing}")

    time_s = np.asarray([parse_time_s(row["time_s_ms"]) for row in rows], dtype=np.float64)
    force = np.asarray(
        [
            [row["control_fx_N"], row["control_fy_N"], row["control_fz_N"]]
            for row in rows
        ],
        dtype=np.float64,
    )
    traj = np.asarray(
        [
            [row["tcp_x_m"], row["tcp_y_m"], row["tcp_z_m"]]
            for row in rows
        ],
        dtype=np.float64,
    )
    return unique_monotonic(time_s, force, traj)


def build_admittance_dataset(cfg, normalization, raw_root, pattern, sample_rate_hz):
    search_pattern = os.path.join(raw_root, "**", pattern)
    paths = sorted(glob.glob(search_pattern, recursive=True))
    if not paths:
        raise FileNotFoundError(f"No admittance segment files matched: {search_pattern}")

    min_length = int(cfg["data"]["hist_len"]) + int(cfg["data"]["pred_len"])
    trajectories = []
    skipped = 0
    for path in paths:
        time_s, force, traj = load_admittance_segment(path)
        target_time = make_target_time(time_s, sample_rate_hz)
        if len(target_time) < min_length:
            skipped += 1
            continue
        trajectories.append(
            {
                "path": path,
                "force": resample_array(time_s, force, target_time).astype(np.float32),
                "traj": resample_array(time_s, traj, target_time).astype(np.float32),
            }
        )

    if not trajectories:
        raise RuntimeError(
            f"No admittance trajectories long enough for hist_len+pred_len={min_length}."
        )

    dataset = MultiTrajectoryDataset(
        trajectories=trajectories,
        hist_len=cfg["data"]["hist_len"],
        pred_len=cfg["data"]["pred_len"],
        normalization=normalization,
        axis_mode=cfg["data"].get("axis_mode", "joint_xyz"),
        axis_dim=cfg["data"].get("raw_traj_dim", cfg["data"]["traj_dim"]),
        sample_stride=resolve_sample_stride(
            cfg["data"].get("sample_interval_ms", 10),
            int(round(1000.0 / float(sample_rate_hz))),
        ),
    )
    dataset.source_description = (
        f"admittance:{raw_root} ({len(trajectories)} segments, "
        f"{sample_rate_hz:g} Hz, skipped {skipped})"
    )
    return dataset


def predict_window_axes(
    cfg,
    dataset,
    condition_encoder,
    diffusion,
    normalization,
    device,
    traj_id,
    t,
    ddim_steps,
    eta,
    force_override="dataset",
    small_force=1e-6,
):
    hist_len = cfg["data"]["hist_len"]
    pred_len = cfg["data"]["pred_len"]
    axis_dim = int(getattr(dataset, "axis_dim", cfg["data"].get("raw_traj_dim", 2)))
    start = int(t) - hist_len + 1
    end = int(t) + 1

    force_hist = dataset.trajectories[int(traj_id)]["force"][start:end, :axis_dim]
    delta_force_hist = dataset.trajectories[int(traj_id)]["delta_force"][start:end, :axis_dim]

    if force_override != "dataset":
        if force_override == "zero":
            force_value = 0.0
        elif force_override == "small":
            force_value = small_force
        else:
            raise ValueError(f"Unknown force_override: {force_override}")
        raw_force = np.full((hist_len, axis_dim), force_value, dtype=np.float32)
        force_hist = normalize_force(raw_force, normalization).astype(np.float32)
        delta_force_hist = normalize_delta_force(
            np.zeros((hist_len, axis_dim), dtype=np.float32),
            normalization
        ).astype(np.float32)

    force_tensor = torch.from_numpy(force_hist[None]).to(device, non_blocking=True)
    delta_force_tensor = torch.from_numpy(delta_force_hist[None]).to(
        device, non_blocking=True
    )
    condition = condition_encoder(
        force_tensor,
        delta_force_tensor,
    )
    pred = ddim_sample(
        diffusion=diffusion,
        condition=condition,
        horizon=pred_len,
        traj_dim=cfg["data"]["traj_dim"],
        ddim_steps=ddim_steps,
        eta=eta,
    )
    pred_norm = pred[0].detach().cpu().numpy()
    pred_delta = denormalize_action(pred_norm, normalization).astype(np.float32)
    return pred_delta


AXIS_NAMES = ("x", "y", "z", "d3", "d4", "d5")
AXIS_COLORS = ("#2563eb", "#dc2626", "#9333ea", "#059669", "#ea580c", "#475569")


def axis_name(index):
    return AXIS_NAMES[index] if index < len(AXIS_NAMES) else f"d{index}"


def axis_color(index):
    return AXIS_COLORS[index] if index < len(AXIS_COLORS) else None


def plot_components(ax, data, label_prefix, linestyle="-", linewidth=1.3, alpha=1.0):
    for axis in range(data.shape[1]):
        name = axis_name(axis)
        ax.plot(
            data[:, axis],
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=alpha,
            color=axis_color(axis),
            label=f"{label_prefix} {name}",
        )


def plot_single_rollout(ax, item):
    metric_horizon_steps = item.get("metric_horizon_steps")
    pred = item["pred"]
    initial = item.get("initial", item.get("target"))
    optimized = item.get("optimized", item.get("target"))
    if metric_horizon_steps is not None:
        pred = pred[:metric_horizon_steps]
        if initial is not None:
            initial = initial[:metric_horizon_steps]
        if optimized is not None:
            optimized = optimized[:metric_horizon_steps]
    pred = pred * POSITION_SCALE
    if initial is not None:
        initial = initial * POSITION_SCALE
    if optimized is not None:
        optimized = optimized * POSITION_SCALE
    pred_label = item.get("pred_label", "ddim prediction")
    start = item["start"] * POSITION_SCALE
    traj_dim = pred.shape[1]

    if traj_dim >= 3:
        ax.scatter(
            start[0], start[1], start[2],
            color="#16a34a", s=28, marker="o", label="start",
        )
        if initial is not None:
            ax.plot(
                initial[:, 0], initial[:, 1], initial[:, 2],
                color="0.5", linestyle="--", linewidth=1.5, label="initial action",
            )
        if optimized is not None:
            ax.plot(
                optimized[:, 0], optimized[:, 1], optimized[:, 2],
                color="#059669", linewidth=1.8, label="optimized action",
            )
        ax.plot(
            pred[:, 0], pred[:, 1], pred[:, 2],
            color="#2563eb", linewidth=1.8, label=pred_label,
        )
        ax.scatter(
            pred[-1, 0], pred[-1, 1], pred[-1, 2],
            color="#2563eb", s=30, marker="^", label="prediction end",
        )
        ax.set_zlabel(f"z ({POSITION_UNIT})")
    else:
        ax.scatter(
            start[0], start[1],
            color="#16a34a", s=28, marker="o", zorder=4, label="start",
        )
        if initial is not None:
            ax.plot(
                initial[:, 0], initial[:, 1],
                color="0.5", linestyle="--", linewidth=1.5, label="initial action",
            )
        if optimized is not None:
            ax.plot(
                optimized[:, 0], optimized[:, 1],
                color="#059669", linewidth=1.8, label="optimized action",
            )
        ax.plot(pred[:, 0], pred[:, 1], color="#2563eb", linewidth=1.8, label=pred_label)
        ax.scatter(
            pred[-1, 0], pred[-1, 1],
            color="#2563eb", s=30, marker="^", zorder=4, label="prediction end",
        )
        ax.axis("equal")
    ax.set_title(item["title"], fontsize=10)
    ax.set_xlabel(f"x ({POSITION_UNIT})")
    ax.set_ylabel(f"y ({POSITION_UNIT})")
    ax.grid(True, alpha=0.25)


def save_delta_io_plot(plt, rollouts, output_dir, ddim_steps):
    rows = len(rollouts)
    fig, axes = plt.subplots(rows, 7, figsize=(29, 2.2 * rows), constrained_layout=True)
    axes = np.atleast_2d(axes)

    for row_idx, item in enumerate(rollouts):
        delta_f = item["input_delta_f"]
        input_force = item["input_force"]
        future_force = item["future_force"]
        input_traj = item["input_traj"] * POSITION_SCALE
        input_delta_x = item["input_delta_x"] * POSITION_SCALE
        initial_delta_x = item["initial_delta_x"] * POSITION_SCALE
        actual_delta_x = item["actual_delta_x"] * POSITION_SCALE
        output_delta_x = item["output_delta_x"] * POSITION_SCALE
        initial_delta_delta_x = item["initial_delta_delta_x"] * POSITION_SCALE
        actual_delta_delta_x = item["actual_delta_delta_x"] * POSITION_SCALE

        ax = axes[row_idx, 0]
        plot_components(ax, input_force, "force", linewidth=1.4)
        ax.set_ylabel(item["short_title"], fontsize=9)
        ax.grid(True, alpha=0.25)
        if row_idx == 0:
            ax.set_title("input force (N)")
            ax.legend(loc="best", fontsize=7)

        ax = axes[row_idx, 1]
        plot_components(ax, future_force, "force", linewidth=1.4)
        ax.grid(True, alpha=0.25)
        if row_idx == 0:
            ax.set_title("actual future force (N)")
            ax.legend(loc="best", fontsize=7)

        ax = axes[row_idx, 2]
        plot_data = input_traj - input_traj[:1]
        plot_components(ax, plot_data, "traj", linewidth=1.4)
        ax.grid(True, alpha=0.25)
        if row_idx == 0:
            ax.set_title(f"input trajectory, same start ({POSITION_UNIT})")
            ax.legend(loc="best", fontsize=7)

        ax = axes[row_idx, 3]
        plot_components(ax, delta_f, "delta F", linewidth=1.4)
        ax.grid(True, alpha=0.25)
        if row_idx == 0:
            ax.set_title("input delta F (N)")
            ax.legend(loc="best", fontsize=7)

        ax = axes[row_idx, 4]
        plot_components(ax, input_delta_x, "delta x", linewidth=1.4)
        ax.grid(True, alpha=0.25)
        if row_idx == 0:
            ax.set_title(f"input delta x ({POSITION_UNIT})")
            ax.legend(loc="best", fontsize=7)

        ax = axes[row_idx, 5]
        for axis in range(initial_delta_x.shape[1]):
            name = axis_name(axis)
            color = axis_color(axis)
            ax.plot(
                initial_delta_x[:, axis],
                color=color,
                linestyle=":",
                linewidth=1.2,
                alpha=0.65,
                label=f"initial delta {name}",
            )
            ax.plot(
                actual_delta_x[:, axis],
                color=color,
                linewidth=1.5,
                label=f"optimized delta {name}",
            )
            ax.plot(
                output_delta_x[:, axis],
                color=color,
                linestyle="--",
                linewidth=1.2,
                alpha=0.8,
                label=f"output delta {name}",
            )
        ax.grid(True, alpha=0.25)
        if row_idx == 0:
            ax.set_title(
                f"initial vs optimized vs output delta x ({POSITION_UNIT}), "
                f"ddim{ddim_steps}"
            )
            ax.legend(loc="best", fontsize=5, ncols=3)

        ax = axes[row_idx, 6]
        for axis in range(initial_delta_delta_x.shape[1]):
            name = axis_name(axis)
            color = axis_color(axis)
            ax.plot(
                initial_delta_delta_x[:, axis],
                color=color,
                linestyle="--",
                linewidth=1.2,
                alpha=0.65,
                label=f"initial ddx {name}",
            )
            ax.plot(
                actual_delta_delta_x[:, axis],
                color=color,
                linewidth=1.5,
                label=f"optimized ddx {name}",
            )
        ax.grid(True, alpha=0.25)
        if row_idx == 0:
            ax.set_title(f"initial vs optimized delta-delta x ({POSITION_UNIT})")
            ax.legend(loc="best", fontsize=5, ncols=2)

    for ax in axes[-1]:
        ax.set_xlabel("step")

    delta_path = os.path.join(
        output_dir,
        f"current_strategy_ddim{ddim_steps}_delta_io_{rows}.png",
    )
    fig.savefig(delta_path, dpi=300)
    plt.close(fig)
    return delta_path


@torch.no_grad()
def save_visual_rollouts(
    cfg,
    dataset,
    condition_encoder,
    diffusion,
    normalization,
    device,
    force_override,
    small_force,
    plot_seed,
    ddim_steps,
    metric_horizon_steps=None,
    output_dir="outputs/figures",
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist_len = cfg["data"]["hist_len"]
    pred_len = cfg["data"]["pred_len"]
    force_dim = cfg["data"]["force_dim"]
    traj_dim = cfg["data"]["traj_dim"]
    num_samples = 6
    eta = float(cfg["scheduler"].get("ddim_eta", 0.0))
    seed = None if plot_seed is None else int(plot_seed)
    rng = np.random.default_rng(seed)

    random_count = max(0, num_samples - 1)
    replace = random_count > len(dataset)
    sample_indices = rng.choice(len(dataset), size=random_count, replace=replace)
    print(
        f"plot seed: {seed if seed is not None else 'random'}, sampled indices: "
        f"{', '.join(str(int(idx)) for idx in sample_indices)}",
        flush=True,
    )

    rollouts = []
    if seed is not None:
        set_seed(seed)
    for display_idx, sample_idx in enumerate(sample_indices, start=1):
        sample = dataset[int(sample_idx)]
        batch = make_single_batch(sample)
        traj_id = int(batch["traj_id"][0])
        t = int(batch["t"][0])
        pred_delta = predict_window_axes(
            cfg=cfg,
            dataset=dataset,
            condition_encoder=condition_encoder,
            diffusion=diffusion,
            normalization=normalization,
            device=device,
            traj_id=traj_id,
            t=t,
            ddim_steps=ddim_steps,
            eta=eta,
            force_override=force_override,
            small_force=small_force,
        )
        hist, target = get_raw_window(dataset, traj_id, t, hist_len, pred_len)
        optimized_real = batch["traj_future_optimized_raw"][0].numpy()
        actual_delta_x = np.diff(
            np.concatenate([hist[-1:], optimized_real], axis=0),
            axis=0,
        ).astype(np.float32)
        initial_delta_x = np.diff(
            np.concatenate([hist[-1:], target], axis=0),
            axis=0,
        )
        previous_delta_x = (hist[-1] - hist[-2])[None]
        initial_delta_delta_x = np.diff(
            np.concatenate([previous_delta_x, initial_delta_x], axis=0),
            axis=0,
        ).astype(np.float32)
        actual_delta_delta_x = denormalize_delta_delta_traj(
            batch["future_delta_delta_traj"][0].numpy(),
            normalization,
        ).astype(np.float32)
        input_force = get_input_force_window(dataset, traj_id, t, hist_len)
        future_force = get_future_force_window(dataset, traj_id, t, pred_len)
        input_delta_f = dataset.trajectories[traj_id]["delta_force"][t - hist_len + 1:t + 1]
        input_delta_f = denormalize_delta_force(input_delta_f, normalization).astype(np.float32)
        input_delta_x = dataset.trajectories[traj_id]["traj"][t - hist_len + 1:t + 1]
        input_delta_x = denormalize_traj(input_delta_x, normalization).astype(np.float32)
        pred_real = hist[-1:] + np.cumsum(pred_delta, axis=0)
        initial_smooth = trajectory_smoothness(target)
        optimized_smooth = trajectory_smoothness(optimized_real)
        output_smooth = trajectory_smoothness(pred_real)
        print(
            f"random {display_idx} smooth: "
            f"initial={initial_smooth:.6g}, "
            f"optimized={optimized_smooth:.6g}, "
            f"output={output_smooth:.6g}",
            flush=True,
        )
        rollouts.append(
            {
                "title": f"random {display_idx}: traj {traj_id}, t={t}",
                "start": hist[-1],
                "target": target,
                "initial": target,
                "optimized": optimized_real,
                "pred": pred_real,
                "pred_label": f"ddim{ddim_steps} prediction",
                "short_title": f"random {display_idx}",
                "input_force": input_force,
                "input_delta_f": input_delta_f,
                "input_traj": hist,
                "input_delta_x": input_delta_x,
                "initial_delta_x": initial_delta_x.astype(np.float32),
                "actual_delta_x": actual_delta_x,
                "output_delta_x": pred_delta,
                "initial_delta_delta_x": initial_delta_delta_x,
                "actual_delta_delta_x": actual_delta_delta_x,
                "future_force": future_force,
                "metric_horizon_steps": metric_horizon_steps,
            }
        )

    raw_traj_dim = cfg["data"].get("raw_traj_dim", 2)
    zero_force_raw = np.zeros((1, hist_len, raw_traj_dim), dtype=np.float32)
    zero_traj_delta_raw = np.zeros((1, hist_len, raw_traj_dim), dtype=np.float32)
    zero_force = normalize_force(zero_force_raw, normalization).astype(np.float32)
    zero_delta_force = normalize_delta_force(zero_force_raw, normalization).astype(np.float32)
    zero_condition = condition_encoder(
        torch.from_numpy(zero_force).to(device),
        torch.from_numpy(zero_delta_force).to(device),
    )
    zero_pred = ddim_sample(
        diffusion=diffusion,
        condition=zero_condition,
        horizon=pred_len,
        traj_dim=traj_dim,
        ddim_steps=ddim_steps,
        eta=eta,
    )
    zero_delta = denormalize_action(
        zero_pred[0].detach().cpu().numpy(),
        normalization
    ).astype(np.float32)
    zero_hist = np.zeros((hist_len, raw_traj_dim), dtype=np.float32)
    zero_pred_real = np.cumsum(zero_delta, axis=0)
    print(
        "zero smooth: "
        f"initial={trajectory_smoothness(np.zeros((pred_len, raw_traj_dim), dtype=np.float32)):.6g}, "
        f"optimized={trajectory_smoothness(np.zeros((pred_len, raw_traj_dim), dtype=np.float32)):.6g}, "
        f"output={trajectory_smoothness(zero_pred_real):.6g}",
        flush=True,
    )
    rollouts.append(
        {
            "title": "all-zero trajectory",
            "start": np.zeros((raw_traj_dim,), dtype=np.float32),
            "target": np.zeros((pred_len, raw_traj_dim), dtype=np.float32),
            "initial": np.zeros((pred_len, raw_traj_dim), dtype=np.float32),
            "optimized": np.zeros((pred_len, raw_traj_dim), dtype=np.float32),
            "pred": zero_pred_real,
            "pred_label": f"ddim{ddim_steps} prediction",
            "short_title": "zero",
            "input_force": zero_force_raw[0],
            "input_delta_f": zero_force_raw[0],
            "input_traj": zero_hist,
            "input_delta_x": zero_traj_delta_raw[0],
            "initial_delta_x": np.zeros(
                (pred_len, raw_traj_dim), dtype=np.float32
            ),
            "actual_delta_x": np.zeros(
                (pred_len, raw_traj_dim), dtype=np.float32
            ),
            "output_delta_x": zero_delta,
            "initial_delta_delta_x": np.zeros(
                (pred_len, raw_traj_dim), dtype=np.float32
            ),
            "actual_delta_delta_x": np.zeros(
                (pred_len, raw_traj_dim), dtype=np.float32
            ),
            "future_force": np.zeros((pred_len, raw_traj_dim), dtype=np.float32),
            "metric_horizon_steps": metric_horizon_steps,
        }
    )

    os.makedirs(output_dir, exist_ok=True)
    grid_path = os.path.join(
        output_dir,
        f"current_strategy_ddim{ddim_steps}_trajectory_comparison_{len(rollouts)}.png",
    )
    cols = min(3, max(1, len(rollouts)))
    rows = (len(rollouts) + cols - 1) // cols
    fig = plt.figure(figsize=(5 * cols, 4.5 * rows), constrained_layout=True)
    axes = []
    use_3d = raw_traj_dim >= 3
    for index in range(rows * cols):
        axes.append(
            fig.add_subplot(
                rows,
                cols,
                index + 1,
                projection="3d" if use_3d else None,
            )
        )
    for ax, item in zip(axes, rollouts):
        plot_single_rollout(ax, item)
    for ax in axes[len(rollouts):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.savefig(grid_path, dpi=300)
    plt.close(fig)

    delta_path = save_delta_io_plot(plt, rollouts, output_dir, ddim_steps)

    return grid_path, delta_path


def prepare_force_hist(batch, device, normalization, force_override, small_force):
    if force_override == "dataset":
        return batch["force_hist"].to(device, non_blocking=True)

    if force_override == "zero":
        force_value = 0.0
    elif force_override == "small":
        force_value = small_force
    else:
        raise ValueError(f"Unknown force_override: {force_override}")

    raw_force = np.full(batch["force_hist"].shape, force_value, dtype=np.float32)
    normalized_force = normalize_force(raw_force, normalization).astype(np.float32)
    return torch.from_numpy(normalized_force).to(device, non_blocking=True)


def prepare_delta_force_hist(batch, device, normalization, force_override):
    if force_override == "dataset":
        return batch["delta_force_hist"].to(device, non_blocking=True)

    raw_delta_force = np.zeros(batch["delta_force_hist"].shape, dtype=np.float32)
    normalized_delta_force = normalize_delta_force(raw_delta_force, normalization).astype(np.float32)
    return torch.from_numpy(normalized_delta_force).to(device, non_blocking=True)


def empty_accumulator():
    return {
        "se": 0.0,
        "elements": 0,
        "dist_sum": 0.0,
        "dist_count": 0,
        "fde_sum": 0.0,
        "samples": 0,
        "all_dist": [],
        "fde_dist": [],
    }


def accumulate(acc, pred_real, target_real, metric_horizon_steps=None):
    if metric_horizon_steps is not None:
        horizon = int(metric_horizon_steps)
        pred_real = pred_real[:, :horizon]
        target_real = target_real[:, :horizon]
    diff = (pred_real - target_real) * POSITION_SCALE
    distances = np.linalg.norm(diff, axis=-1)
    acc["se"] += float(np.sum(diff ** 2))
    acc["elements"] += int(diff.size)
    acc["dist_sum"] += float(np.sum(distances))
    acc["dist_count"] += int(distances.size)
    acc["fde_sum"] += float(np.sum(distances[:, -1]))
    acc["samples"] += int(distances.shape[0])
    acc["all_dist"].append(distances.reshape(-1))
    acc["fde_dist"].append(distances[:, -1])


def finish_metrics(acc):
    all_dist = np.concatenate(acc["all_dist"])
    fde_dist = np.concatenate(acc["fde_dist"])
    return {
        "mse": acc["se"] / acc["elements"],
        "ade": acc["dist_sum"] / acc["dist_count"],
        "fde": acc["fde_sum"] / acc["samples"],
        "p95": float(np.percentile(all_dist, 95)),
        "p99": float(np.percentile(all_dist, 99)),
        "fde_p95": float(np.percentile(fde_dist, 95)),
        "fde_p99": float(np.percentile(fde_dist, 99)),
    }


def print_header(header):
    print("\nCurrent strategy")
    print(f"  checkpoint: {header['checkpoint']}")
    print(f"  epoch: {header['epoch']}")
    print(f"  global_cond_dim: {header['global_cond_dim']}")
    print(f"  force_input_mode: {header['force_input_mode']}")
    print(f"  trajectory_input_mode: {header['trajectory_input_mode']}")
    print(f"  normalization_mode: {header['normalization_mode']}")
    print(f"  normalization_source: {header['normalization_source']}")
    print(f"  condition_encoder_mode: {header['condition_encoder_mode']}")
    print(f"  eval_data_source: {header['eval_data_source']}")
    print(f"  processed_data: {header['processed_data']}")
    print(f"  device: {header['device']}")
    print(f"  num_windows: {header['num_windows']}")
    print(
        "  metric_horizon: "
        f"{header['metric_horizon_ms']:.0f} ms "
        f"({header['metric_horizon_steps']} steps)"
    )


def print_table(title, rows, per_sample):
    print(f"\n{title}")
    print(
        f"DDIM | Samples | MSE({POSITION_UNIT}^2) | ADE({POSITION_UNIT}) | "
        f"FDE({POSITION_UNIT}) | p95({POSITION_UNIT}) | p99({POSITION_UNIT}) | "
        "FDE p95 | FDE p99 | Feature | Denoise | Total"
    )
    print("-" * 118)
    for row in rows:
        if per_sample:
            feature_ms = row["feature_ms_per_sample"]
            denoise_ms = row["denoise_ms_per_sample"]
            total_ms = row["inference_ms_per_sample"]
        else:
            feature_ms = row["feature_ms_per_sample"]
            denoise_ms = row["denoise_ms_per_sample"]
            total_ms = row["inference_ms_per_sample"]

        print(
            f"{row['ddim_steps']:>4} | "
            f"{row['num_samples']:>7} | "
            f"{row['mse']:>8.4f} | "
            f"{row['ade']:>7.4f} | "
            f"{row['fde']:>7.4f} | "
            f"{row['p95']:>7.4f} | "
            f"{row['p99']:>7.4f} | "
            f"{row['fde_p95']:>7.4f} | "
            f"{row['fde_p99']:>7.4f} | "
            f"{feature_ms:>6.2f}ms | "
            f"{denoise_ms:>7.2f}ms | "
            f"{total_ms:>6.2f}ms"
        )


def print_latency_summary(rows):
    print("\nSingle-sample latency summary")
    print("DDIM | Feature | Denoise | Total")
    print("---------------------------------")
    for row in rows:
        print(
            f"{row['ddim_steps']:>4} | "
            f"{row['latency_feature_ms']:>6.2f}ms | "
            f"{row['latency_denoise_ms']:>7.2f}ms | "
            f"{row['latency_total_ms']:>6.2f}ms"
        )


@torch.no_grad()
def evaluate_loader(
    tag,
    batch_size,
    max_batches,
    warmup_batches,
    steps_list,
    checkpoint_path,
    checkpoint,
    cfg,
    dataset,
    condition_encoder,
    diffusion,
    normalization,
    device,
    force_override,
    small_force,
    metric_horizon_steps=None,
):
    num_workers = int(cfg["data"]["num_workers"])
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "drop_last": False,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    loader = DataLoader(
        dataset,
        **loader_kwargs,
    )
    rows = []
    eta = float(cfg["scheduler"].get("ddim_eta", 0.0))

    for ddim_steps in steps_list:
        set_seed(cfg["project"]["seed"])
        warmup_iter = iter(loader)
        for _ in range(warmup_batches):
            try:
                batch = next(warmup_iter)
            except StopIteration:
                break
            force_hist = prepare_force_hist(
                batch=batch,
                device=device,
                normalization=normalization,
                force_override=force_override,
                small_force=small_force,
            )
            delta_force_hist = prepare_delta_force_hist(
                batch=batch,
                device=device,
                normalization=normalization,
                force_override=force_override,
            )
            condition = condition_encoder(
                force_hist,
                delta_force_hist
            )
            _ = ddim_sample(
                diffusion=diffusion,
                condition=condition,
                horizon=cfg["data"]["pred_len"],
                traj_dim=cfg["data"]["traj_dim"],
                ddim_steps=ddim_steps,
                eta=eta,
            )
        synchronize(device)

        acc = empty_accumulator()
        feature_ms = 0.0
        denoise_ms = 0.0
        batch_count = 0
        wall_start = time.perf_counter()

        for batch_idx, batch in enumerate(loader):
            if max_batches > 0 and batch_idx >= max_batches:
                break

            force_hist = prepare_force_hist(
                batch=batch,
                device=device,
                normalization=normalization,
                force_override=force_override,
                small_force=small_force,
            )
            delta_force_hist = prepare_delta_force_hist(
                batch=batch,
                device=device,
                normalization=normalization,
                force_override=force_override,
            )
            target = batch["traj_future"].to(device, non_blocking=True)

            synchronize(device)
            start = time.perf_counter()
            condition = condition_encoder(
                force_hist,
                delta_force_hist
            )
            synchronize(device)
            feature_ms += (time.perf_counter() - start) * 1000.0

            start = time.perf_counter()
            pred = ddim_sample(
                diffusion=diffusion,
                condition=condition,
                horizon=cfg["data"]["pred_len"],
                traj_dim=cfg["data"]["traj_dim"],
                ddim_steps=ddim_steps,
                eta=eta,
            )
            synchronize(device)
            denoise_ms += (time.perf_counter() - start) * 1000.0

            pred_real, target_real = recover_rollout(
                pred=pred,
                target=target,
                batch=batch,
                dataset=dataset,
                normalization=normalization,
            )
            accumulate(acc, pred_real, target_real, metric_horizon_steps)
            batch_count += 1

        synchronize(device)
        wall_ms = (time.perf_counter() - wall_start) * 1000.0
        inference_ms = feature_ms + denoise_ms
        is_single_sample = batch_size == 1
        row = {
            "tag": tag,
            "checkpoint": checkpoint_path,
            "epoch": checkpoint.get("epoch"),
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "batch_size": batch_size,
            "force_override": force_override,
            "small_force": small_force if force_override == "small" else "",
            "ddim_steps": ddim_steps,
            "metric_horizon_steps": metric_horizon_steps or cfg["data"]["pred_len"],
            "num_batches": batch_count,
            "num_samples": acc["samples"],
            "position_unit": POSITION_UNIT,
            "mse_unit": f"{POSITION_UNIT}^2",
            **finish_metrics(acc),
            "feature_ms_total": feature_ms,
            "denoise_ms_total": denoise_ms,
            "inference_ms_total": inference_ms,
            "wall_ms_total": wall_ms,
            "feature_ms_per_batch": feature_ms / batch_count,
            "denoise_ms_per_batch": denoise_ms / batch_count,
            "inference_ms_per_batch": inference_ms / batch_count,
            "feature_ms_per_sample": feature_ms / acc["samples"],
            "denoise_ms_per_sample": denoise_ms / acc["samples"],
            "inference_ms_per_sample": inference_ms / acc["samples"],
            "latency_feature_ms": feature_ms / acc["samples"] if is_single_sample else "",
            "latency_denoise_ms": denoise_ms / acc["samples"] if is_single_sample else "",
            "latency_total_ms": inference_ms / acc["samples"] if is_single_sample else "",
        }
        rows.append(row)

    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate the current diffusion policy.")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--single-samples", type=int, default=10)
    parser.add_argument("--single-warmup", type=int, default=10)
    parser.add_argument(
        "--plot-seed",
        type=int,
        default=None,
        help="Optional seed for reproducible rollout selection. By default samples are random.",
    )
    parser.add_argument(
        "--force-override",
        choices=["dataset", "zero", "small"],
        default="dataset",
        help="Replace force-delta input with dataset force delta, zero delta, or a small delta.",
    )
    parser.add_argument(
        "--eval-data-source",
        choices=["training", "admittance"],
        default="training",
        help="Evaluate on the checkpoint training npz data or newly collected admittance txt segments.",
    )
    parser.add_argument(
        "--admittance-root",
        default="../goal_inference_module2/data/raw_admittance",
        help="Root containing target_*/segment_*.txt files for --eval-data-source admittance.",
    )
    parser.add_argument(
        "--admittance-pattern",
        default="segment_*.txt",
        help="Segment file name pattern under --admittance-root.",
    )
    parser.add_argument(
        "--admittance-sample-rate-hz",
        type=float,
        default=100.0,
        help="Resample newly collected admittance logs to this rate before evaluation.",
    )
    parser.add_argument(
        "--metric-horizon-ms",
        type=float,
        default=None,
        help=(
            "Only compute rollout metrics over the first N milliseconds. "
            "For example, 500 evaluates the first 500 ms while the model still predicts its full horizon."
        ),
    )
    parser.add_argument("--small-force", type=float, default=1e-6)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.checkpoint is None:
        args.checkpoint = find_latest_checkpoint(args.checkpoint_dir)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")

    device = torch.device(args.device)
    setup_cuda_performance(device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    cfg = checkpoint["config"]
    normalization = load_normalization(checkpoint)
    if args.eval_data_source == "admittance":
        dataset = build_admittance_dataset(
            cfg=cfg,
            normalization=normalization,
            raw_root=args.admittance_root,
            pattern=args.admittance_pattern,
            sample_rate_hz=args.admittance_sample_rate_hz,
        )
    else:
        dataset = build_dataset(cfg, normalization)
        dataset.source_description = cfg["paths"].get(
            "optimized_action_data", "data/processed_split_optimized_actions"
        )
    condition_encoder, diffusion = build_models(cfg, checkpoint, device)

    batch_size = args.batch_size or int(cfg["eval"]["batch_size"])
    max_batches = (
        args.max_batches
        if args.max_batches is not None
        else int(cfg.get("eval", {}).get("max_batches", 20))
    )
    source_interval_ms = float(cfg["data"].get("sample_interval_ms", 10))
    metric_horizon_steps = None
    if args.metric_horizon_ms is not None:
        metric_horizon_steps = int(round(float(args.metric_horizon_ms) / source_interval_ms))
        metric_horizon_steps = max(1, min(metric_horizon_steps, int(cfg["data"]["pred_len"])))

    header = {
        "checkpoint": args.checkpoint,
        "epoch": checkpoint.get("epoch"),
        "global_cond_dim": checkpoint.get("global_cond_dim"),
        "target_mode": checkpoint.get("target_mode"),
        "normalization_mode": checkpoint.get("normalization_mode"),
        "normalization_source": "checkpoint",
        "force_input_mode": checkpoint.get("force_input_mode"),
        "trajectory_input_mode": checkpoint.get("trajectory_input_mode"),
        "condition_encoder_mode": checkpoint.get("condition_encoder_mode"),
        "processed_data": dataset.source_description,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "num_windows": len(dataset),
        "eval_data_source": args.eval_data_source,
        "metric_horizon_ms": args.metric_horizon_ms or source_interval_ms * int(cfg["data"]["pred_len"]),
        "metric_horizon_steps": metric_horizon_steps or int(cfg["data"]["pred_len"]),
        "force_override": args.force_override,
        "small_force": args.small_force if args.force_override == "small" else "",
    }
    print_header(header)

    throughput_rows = evaluate_loader(
        tag=f"batch{batch_size}_throughput",
        batch_size=batch_size,
        max_batches=max_batches,
        warmup_batches=1,
        steps_list=args.steps,
        checkpoint_path=args.checkpoint,
        checkpoint=checkpoint,
        cfg=cfg,
        dataset=dataset,
        condition_encoder=condition_encoder,
        diffusion=diffusion,
        normalization=normalization,
        device=device,
        force_override=args.force_override,
        small_force=args.small_force,
        metric_horizon_steps=metric_horizon_steps,
    )
    print_table("Batch throughput, per-sample amortized time", throughput_rows, per_sample=False)

    latency_rows = []
    if args.single_samples > 0:
        latency_rows = evaluate_loader(
            tag="single_sample_latency",
            batch_size=1,
            max_batches=args.single_samples,
            warmup_batches=args.single_warmup,
            steps_list=args.steps,
            checkpoint_path=args.checkpoint,
            checkpoint=checkpoint,
            cfg=cfg,
            dataset=dataset,
            condition_encoder=condition_encoder,
            diffusion=diffusion,
            normalization=normalization,
            device=device,
            force_override=args.force_override,
            small_force=args.small_force,
            metric_horizon_steps=metric_horizon_steps,
        )
        print_table("Single-sample latency", latency_rows, per_sample=True)
        print_latency_summary(latency_rows)
    else:
        print("\nSingle-sample latency skipped (--single-samples <= 0).")

    rows = throughput_rows + latency_rows

    if args.output is None:
        epoch = checkpoint.get("epoch", "unknown")
        suffix = "" if args.force_override == "dataset" else f"_{args.force_override}_force"
        data_suffix = "" if args.eval_data_source == "training" else "_admittance"
        horizon_suffix = "" if args.metric_horizon_ms is None else f"_{int(args.metric_horizon_ms)}ms"
        args.output = f"outputs/eval/current_strategy_epoch_{epoch}{data_suffix}{suffix}{horizon_suffix}_cuda.csv"

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"saved {args.output}", flush=True)

    grid_path, delta_path = save_visual_rollouts(
        cfg=cfg,
        dataset=dataset,
        condition_encoder=condition_encoder,
        diffusion=diffusion,
        normalization=normalization,
        device=device,
        force_override=args.force_override,
        small_force=args.small_force,
        plot_seed=args.plot_seed,
        ddim_steps=args.steps[0],
        metric_horizon_steps=metric_horizon_steps,
    )
    print(f"saved {grid_path}", flush=True)
    print(f"saved {delta_path}", flush=True)


if __name__ == "__main__":
    main()
