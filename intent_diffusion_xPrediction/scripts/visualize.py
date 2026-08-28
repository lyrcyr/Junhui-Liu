import argparse
import glob
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.io import ensure_dir, load_yaml


POSITION_SCALE = 1000.0
POSITION_UNIT = "mm"


def find_data_path(cfg, data_path):
    if data_path is not None:
        return data_path
    use_optimized_actions = bool(cfg.get("action_optimization", {}).get("enabled", False))
    data_dir = (
        cfg["paths"].get("optimized_action_data", cfg["paths"]["processed_data"])
        if use_optimized_actions
        else cfg["paths"]["processed_data"]
    )
    paths = sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))
    if not paths:
        raise FileNotFoundError(f"No npz files found in {data_dir}")
    return paths[0]


def plot_force(force, output_path):
    labels = ["fx", "fy", "fz", "f3", "f4", "f5"]
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for axis in range(force.shape[1]):
        label = labels[axis] if axis < len(labels) else f"f{axis}"
        ax.plot(force[:, axis], linewidth=1.0, label=label)
    ax.set_title("Interaction Force")
    ax.set_xlabel("time step")
    ax.set_ylabel("force")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_trajectory(traj, output_path):
    traj_plot = traj * POSITION_SCALE
    if traj.shape[1] >= 3:
        fig = plt.figure(figsize=(7, 6), constrained_layout=True)
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(traj_plot[:, 0], traj_plot[:, 1], traj_plot[:, 2], linewidth=1.4)
        ax.set_zlabel(f"z ({POSITION_UNIT})")
    else:
        fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
        ax.plot(traj_plot[:, 0], traj_plot[:, 1], linewidth=1.4)
        ax.axis("equal")
    ax.set_title("Trajectory")
    ax.set_xlabel(f"x ({POSITION_UNIT})")
    ax.set_ylabel(f"y ({POSITION_UNIT})")
    ax.grid(True, alpha=0.25)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize processed force and trajectory npz data.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--output-dir", default="outputs/figures")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    data_path = find_data_path(cfg, args.data)
    with np.load(data_path) as data:
        force = data["force"].astype(np.float32)
        traj = data["traj"].astype(np.float32)

    ensure_dir(args.output_dir)
    force_path = os.path.join(args.output_dir, "force.png")
    traj_path = os.path.join(args.output_dir, "trajectory.png")
    plot_force(force, force_path)
    plot_trajectory(traj, traj_path)

    print(f"Data: {data_path}")
    print(f"force: {force.shape}, traj: {traj.shape}")
    print(f"Saved {force_path}")
    print(f"Saved {traj_path}")


if __name__ == "__main__":
    main()
