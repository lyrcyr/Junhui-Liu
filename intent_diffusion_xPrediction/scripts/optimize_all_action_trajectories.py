"""Rollingly optimize trajectory actions with fixed-endpoint smooth windows.

The measured ``traj`` is kept unchanged for training state input.  A copy of the
trajectory is optimized with overlapping windows, then ``action`` is saved as the
delta of that optimized copy.
"""

import argparse
import glob
import os
import random
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.io import ensure_dir, load_yaml


POSITION_SCALE = 1000.0
POSITION_UNIT = "mm"


def resolve_default_paths(config_path):
    cfg = load_yaml(config_path)
    return (
        cfg["paths"]["processed_data"],
        cfg["paths"].get("optimized_action_data", cfg["paths"]["processed_data"]),
        cfg.get("paths", {}).get("figures", "outputs/figures"),
    )


def make_window_starts(length, window_size, stride):
    if length < window_size:
        return []
    starts = list(range(0, length - window_size + 1, stride))
    last_start = length - window_size
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def optimize_fixed_endpoint_window(window):
    """Analytic minimum of squared second difference with fixed endpoints."""
    alpha = np.linspace(0.0, 1.0, len(window), dtype=np.float32)[:, None]
    return (1.0 - alpha) * window[:1] + alpha * window[-1:]


def load_npz_arrays(path):
    with np.load(path) as data:
        if "force" not in data or "traj" not in data:
            raise KeyError(f"{path} must contain 'force' and 'traj' arrays")
        return {key: data[key].copy() for key in data.files}


def load_record(path, window_size, stride):
    arrays = load_npz_arrays(path)
    force = arrays["force"].astype(np.float32)
    traj = arrays["traj"].astype(np.float32)

    if force.ndim != 2 or traj.ndim != 2:
        raise ValueError(f"{path}: force/traj must be 2D, got {force.shape}, {traj.shape}")
    if len(force) != len(traj):
        raise ValueError(f"{path}: force/traj length mismatch: {len(force)} vs {len(traj)}")
    starts = make_window_starts(len(traj), window_size, stride)
    if not starts:
        raise ValueError(
            f"{path}: trajectory length {len(traj)} is shorter than window size {window_size}"
        )
    return {
        "path": path,
        "arrays": arrays,
        "force": force,
        "traj": traj,
        "optimized_traj": traj.astype(np.float32, copy=True),
        "starts": starts,
    }


def optimize_records(records, window_size):
    max_windows = max(len(record["starts"]) for record in records)
    for window_index in range(max_windows):
        for record in records:
            if window_index >= len(record["starts"]):
                continue
            start = record["starts"][window_index]
            end = start + window_size
            record["optimized_traj"][start:end] = optimize_fixed_endpoint_window(
                record["optimized_traj"][start:end]
            )

        if (window_index + 1) % 100 == 0 or window_index + 1 == max_windows:
            print(f"Window round {window_index + 1}/{max_windows}")


def save_record(record, input_dir, output_dir, window_size, stride):
    arrays = record["arrays"]
    force = record["force"]
    traj = record["traj"]
    optimized_traj = record["optimized_traj"]
    starts = record["starts"]
    action = np.diff(optimized_traj, axis=0).astype(np.float32)

    relative_path = os.path.relpath(record["path"], input_dir)
    output_path = os.path.join(output_dir, relative_path)
    ensure_dir(os.path.dirname(output_path))

    output = {key: value for key, value in arrays.items() if key != "action"}
    output["force"] = force
    output["traj"] = traj
    output["optimized_traj"] = optimized_traj.astype(np.float32)
    output["action"] = action
    output["action_optimization"] = np.asarray("fixed_endpoint_second_difference")
    output["action_window_size"] = np.asarray(window_size, dtype=np.int64)
    output["action_stride"] = np.asarray(stride, dtype=np.int64)
    output["action_overlap"] = np.asarray(window_size - stride, dtype=np.int64)
    np.savez_compressed(output_path, **output)

    print(
        f"Saved {output_path}: force={force.shape}, traj={traj.shape}, "
        f"optimized_traj={optimized_traj.shape}, action={action.shape}, "
        f"windows={len(starts)}"
    )
    return {
        "path": output_path,
        "traj": traj,
        "optimized_traj": optimized_traj,
        "starts": starts,
    }


def choose_random_segments(records, num_segments, segment_length, seed):
    candidates = [
        record for record in records
        if len(record["traj"]) >= segment_length
    ]
    if not candidates:
        raise ValueError(f"No trajectories are at least {segment_length} samples long")

    rng = random.Random(seed)
    selected = []
    for _ in range(num_segments):
        record = rng.choice(candidates)
        start = rng.randint(0, len(record["traj"]) - segment_length)
        end = start + segment_length
        selected.append(
            {
                "path": record["path"],
                "start": start,
                "original": record["traj"][start:end],
                "optimized": record["optimized_traj"][start:end],
            }
        )
    return selected


def plot_segment_comparison(segments, output_path):
    rows = len(segments)
    fig = plt.figure(figsize=(14, max(3.0 * rows, 8.0)), constrained_layout=True)
    colors = {
        "orig": "#64748b",
        "opt": "#059669",
        "dx": "#2563eb",
        "dy": "#dc2626",
        "dz": "#9333ea",
    }

    for index, segment in enumerate(segments, start=1):
        original = segment["original"]
        optimized = segment["optimized"]
        traj_dim = original.shape[1]
        original_plot = original * POSITION_SCALE
        optimized_plot = optimized * POSITION_SCALE

        if traj_dim >= 3:
            ax_traj = fig.add_subplot(rows, 2, 2 * index - 1, projection="3d")
            ax_traj.plot(
                original_plot[:, 0], original_plot[:, 1], original_plot[:, 2],
                color=colors["orig"], linewidth=1.2, label="original",
            )
            ax_traj.plot(
                optimized_plot[:, 0], optimized_plot[:, 1], optimized_plot[:, 2],
                color=colors["opt"], linewidth=1.6, label="optimized",
            )
            ax_traj.set_zlabel(f"z ({POSITION_UNIT})")
        else:
            ax_traj = fig.add_subplot(rows, 2, 2 * index - 1)
            ax_traj.plot(
                original_plot[:, 0], original_plot[:, 1],
                color=colors["orig"], linewidth=1.2, label="original",
            )
            ax_traj.plot(
                optimized_plot[:, 0], optimized_plot[:, 1],
                color=colors["opt"], linewidth=1.6, label="optimized",
            )
            ax_traj.axis("equal")
        ax_traj.set_title(f"{index}. trajectory, start={segment['start']}")
        ax_traj.set_xlabel(f"x ({POSITION_UNIT})")
        ax_traj.set_ylabel(f"y ({POSITION_UNIT})")
        ax_traj.grid(True, alpha=0.25)
        if index == 1:
            ax_traj.legend(frameon=False)

        ax_delta = fig.add_subplot(rows, 2, 2 * index)
        original_delta = np.diff(original, axis=0) * POSITION_SCALE
        optimized_delta = np.diff(optimized, axis=0) * POSITION_SCALE
        axis_labels = ["x", "y", "z"]
        axis_colors = [colors["dx"], colors["dy"], colors["dz"]]
        for axis in range(traj_dim):
            label = axis_labels[axis] if axis < len(axis_labels) else f"d{axis}"
            color = axis_colors[axis] if axis < len(axis_colors) else None
            ax_delta.plot(
                original_delta[:, axis],
                "--",
                color=color,
                linewidth=1.0,
                alpha=0.55,
                label=f"original delta {label}",
            )
            ax_delta.plot(
                optimized_delta[:, axis],
                "-",
                color=color,
                linewidth=1.3,
                label=f"optimized delta {label}",
            )
        ax_delta.set_title(f"{index}. delta position")
        ax_delta.set_xlabel("step")
        ax_delta.set_ylabel(f"delta ({POSITION_UNIT})")
        ax_delta.grid(True, alpha=0.25)
        if index == 1:
            ax_delta.legend(frameon=False, ncols=2, fontsize=8)

    ensure_dir(os.path.dirname(output_path))
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    print(f"Saved comparison figure: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Optimize complete trajectories with rolling fixed-endpoint smooth "
            "windows and save optimized delta-position actions."
        )
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--overlap", type=int, default=5)
    parser.add_argument("--plot-segments", type=int, default=10)
    parser.add_argument("--plot-length", type=int, default=100)
    parser.add_argument("--plot-output", default=None)
    parser.add_argument("--seed", type=int, default=20)
    args = parser.parse_args()

    if args.window_size < 3:
        raise ValueError("--window-size must be at least 3")
    if args.overlap < 0 or args.overlap >= args.window_size:
        raise ValueError("--overlap must be in [0, window_size)")
    stride = args.window_size - args.overlap

    default_input, default_output, default_figures = resolve_default_paths(args.config)
    input_dir = args.input_dir or default_input
    output_dir = args.output_dir or default_output
    plot_output = args.plot_output or os.path.join(
        default_figures,
        "rolling_trajectory_optimization_10x100.png",
    )

    paths = sorted(glob.glob(os.path.join(input_dir, "**", "*.npz"), recursive=True))
    if not paths:
        raise FileNotFoundError(f"No npz files found in {input_dir}")
    if os.path.abspath(input_dir) == os.path.abspath(output_dir):
        raise ValueError("input-dir and output-dir must be different")

    records = [
        load_record(
            path=path,
            window_size=args.window_size,
            stride=stride,
        )
        for path in paths
    ]
    total_windows = sum(len(record["starts"]) for record in records)
    print(
        f"Loaded {len(records)} trajectories with {total_windows} total windows. "
        "Using analytic fixed-endpoint second-difference solution."
    )
    optimize_records(
        records=records,
        window_size=args.window_size,
    )
    records = [
        save_record(
            record=record,
            input_dir=input_dir,
            output_dir=output_dir,
            window_size=args.window_size,
            stride=stride,
        )
        for record in records
    ]

    if args.plot_segments > 0:
        segments = choose_random_segments(
            records=records,
            num_segments=args.plot_segments,
            segment_length=args.plot_length,
            seed=args.seed,
        )
        plot_segment_comparison(segments, plot_output)

    print(
        f"Saved {len(records)} optimized action files "
        f"(window={args.window_size}, overlap={args.overlap}, stride={stride}, "
        "method=analytic)."
    )


if __name__ == "__main__":
    main()
