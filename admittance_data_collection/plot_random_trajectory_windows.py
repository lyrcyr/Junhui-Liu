#!/usr/bin/env python3
import argparse
import bisect
import csv
import random
from pathlib import Path


def parse_elapsed_time(value):
    if ":" in value:
        seconds, milliseconds = value.split(":", 1)
        return int(seconds) + int(milliseconds) / 1000.0
    return float(value)


def find_latest_log(log_root):
    candidates = list(log_root.glob("ur7e_session_*/ur7e_joint_force.txt"))
    candidates.extend(
        log_root.glob("admittance_collection/ur7e_session_*/ur7e_joint_force.txt")
    )
    candidates = sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"no ur7e_joint_force.txt found under {log_root}")
    return candidates[0]


def load_tcp_trajectory(log_path):
    times = []
    xs = []
    ys = []
    zs = []

    with log_path.open("r", encoding="utf-8", newline="") as log_file:
        reader = csv.DictReader(log_file)
        required_columns = {"time_s_ms", "tcp_x_m", "tcp_y_m", "tcp_z_m"}
        if not required_columns.issubset(reader.fieldnames or []):
            missing = ", ".join(sorted(required_columns - set(reader.fieldnames or [])))
            raise ValueError(f"missing required columns: {missing}")

        for row in reader:
            times.append(parse_elapsed_time(row["time_s_ms"]))
            xs.append(float(row["tcp_x_m"]))
            ys.append(float(row["tcp_y_m"]))
            zs.append(float(row["tcp_z_m"]))

    if len(times) < 2:
        raise ValueError("not enough trajectory points")

    return times, xs, ys, zs


def sample_windows(times, count, window_s, rng):
    latest_start_time = times[-1] - window_s
    valid_start_indices = [
        index for index, time_s in enumerate(times) if time_s <= latest_start_time
    ]
    if not valid_start_indices:
        raise ValueError(f"log duration is shorter than {window_s:.3f} s")

    if len(valid_start_indices) <= count:
        return valid_start_indices

    return sorted(rng.sample(valid_start_indices, count))


def extract_windows(times, xs, ys, zs, start_indices, window_s):
    windows = []
    for start_index in start_indices:
        start_time = times[start_index]
        end_time = start_time + window_s
        end_index = bisect.bisect_right(times, end_time)
        windows.append(
            {
                "start_time": start_time,
                "end_time": times[end_index - 1],
                "times": [time_s - start_time for time_s in times[start_index:end_index]],
                "xs": xs[start_index:end_index],
                "ys": ys[start_index:end_index],
                "zs": zs[start_index:end_index],
            }
        )
    return windows


def optimize_fixed_endpoint_smooth(window, steps, relaxation, downsample_s):
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("numpy is required to optimize trajectory windows") from exc

    original_times = np.array(window["times"], dtype=float)
    points = np.column_stack((window["xs"], window["ys"], window["zs"]))
    if len(points) < 3:
        return points

    sparse_times = list(np.arange(original_times[0], original_times[-1], downsample_s))
    if not sparse_times or sparse_times[0] != original_times[0]:
        sparse_times.insert(0, original_times[0])
    if sparse_times[-1] != original_times[-1]:
        sparse_times.append(original_times[-1])
    sparse_times = np.array(sparse_times, dtype=float)

    sparse_points = np.column_stack(
        (
            np.interp(sparse_times, original_times, points[:, 0]),
            np.interp(sparse_times, original_times, points[:, 1]),
            np.interp(sparse_times, original_times, points[:, 2]),
        )
    )
    optimized_sparse = sparse_points.copy()
    if len(optimized_sparse) < 3:
        return sparse_points

    for _ in range(steps):
        previous = optimized_sparse.copy()
        optimized_sparse[1:-1] = previous[1:-1] + relaxation * (
            0.5 * (previous[:-2] + previous[2:]) - previous[1:-1]
        )
        optimized_sparse[0] = sparse_points[0]
        optimized_sparse[-1] = sparse_points[-1]

    return np.column_stack(
        (
            np.interp(original_times, sparse_times, optimized_sparse[:, 0]),
            np.interp(original_times, sparse_times, optimized_sparse[:, 1]),
            np.interp(original_times, sparse_times, optimized_sparse[:, 2]),
        )
    )


def plot_windows(windows, output_path, window_s, optimization_steps, relaxation, downsample_s):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required to plot trajectory windows") from exc

    fig = plt.figure(figsize=(15, 14))
    fig.suptitle(
        "Random TCP Trajectory Windows "
        f"({window_s * 1000:.0f} ms, optimize at {downsample_s * 1000:.0f} ms)"
    )

    for plot_index, window in enumerate(windows, start=1):
        optimized = optimize_fixed_endpoint_smooth(
            window, optimization_steps, relaxation, downsample_s
        )
        axis = fig.add_subplot(4, 3, plot_index, projection="3d")
        axis_xy = fig.add_subplot(4, 3, plot_index + 6)
        axis.plot(window["xs"], window["ys"], window["zs"], linewidth=1.2, label="original")
        axis.plot(
            optimized[:, 0],
            optimized[:, 1],
            optimized[:, 2],
            linewidth=1.2,
            label="optimized",
        )
        axis.scatter(window["xs"][0], window["ys"][0], window["zs"][0], s=18, label="start")
        axis.scatter(window["xs"][-1], window["ys"][-1], window["zs"][-1], s=18, label="end")
        axis.set_title(
            f"{window['start_time']:.3f}-{window['end_time']:.3f}s, {len(window['times'])} pts"
        )
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)")
        axis.set_zlabel("Z (m)")
        axis.legend(loc="best")

        axis_xy.plot(window["xs"], window["ys"], linewidth=1.2, label="original")
        axis_xy.plot(
            optimized[:, 0],
            optimized[:, 1],
            linewidth=1.2,
            label="optimized",
        )
        axis_xy.scatter(window["xs"][0], window["ys"][0], s=18, label="start")
        axis_xy.scatter(window["xs"][-1], window["ys"][-1], s=18, label="end")
        axis_xy.set_title(f"{window['start_time']:.3f}-{window['end_time']:.3f}s XY")
        axis_xy.set_xlabel("X (m)")
        axis_xy.set_ylabel("Y (m)")
        axis_xy.grid(True, alpha=0.3)
        axis_xy.axis("equal")
        axis_xy.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_delta_x_comparison(windows, output_path, steps, relaxation, downsample_s):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required to plot delta x comparison") from exc

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=False)
    fig.suptitle(
        "Delta X Before/After Smooth Optimization "
        f"({steps} steps, optimize at {downsample_s * 1000:.0f} ms)"
    )

    for axis, window in zip(axes.flat, windows):
        optimized = optimize_fixed_endpoint_smooth(
            window, steps, relaxation, downsample_s
        )
        original_delta_x = [(x_value - window["xs"][0]) * 1000.0 for x_value in window["xs"]]
        optimized_delta_x = (optimized[:, 0] - optimized[0, 0]) * 1000.0
        time_ms = [time_s * 1000.0 for time_s in window["times"]]

        axis.plot(time_ms, original_delta_x, linewidth=1.1, label="original")
        axis.plot(time_ms, optimized_delta_x, linewidth=1.1, label="optimized")
        axis.scatter(time_ms[0], original_delta_x[0], s=12)
        axis.scatter(time_ms[-1], original_delta_x[-1], s=12)
        axis.set_title(
            f"{window['start_time']:.3f}-{window['end_time']:.3f}s"
        )
        axis.set_xlabel("Time (ms)")
        axis.set_ylabel("Delta X (mm)")
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Randomly sample TCP trajectory windows from the latest UR7e log."
    )
    parser.add_argument("--log", type=Path, help="Path to ur7e_joint_force.txt")
    parser.add_argument("--log-root", type=Path, default=Path("logs"))
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--window-ms", type=float, default=200.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--delta-x-output", type=Path)
    parser.add_argument("--opt-steps", type=int, default=100)
    parser.add_argument("--opt-relaxation", type=float, default=0.25)
    parser.add_argument("--opt-downsample-ms", type=float, default=10.0)
    args = parser.parse_args()

    log_path = args.log or find_latest_log(args.log_root)
    output_path = args.output or log_path.with_name("random_trajectory_windows.png")
    delta_x_output_path = args.delta_x_output or log_path.with_name(
        "random_trajectory_delta_x_optimized.png"
    )
    times, xs, ys, zs = load_tcp_trajectory(log_path)
    rng = random.Random(args.seed)
    window_s = args.window_ms / 1000.0
    start_indices = sample_windows(times, args.count, window_s, rng)
    windows = extract_windows(times, xs, ys, zs, start_indices, window_s)

    plot_windows(
        windows,
        output_path,
        window_s,
        optimization_steps=args.opt_steps,
        relaxation=args.opt_relaxation,
        downsample_s=args.opt_downsample_ms / 1000.0,
    )
    plot_delta_x_comparison(
        windows,
        delta_x_output_path,
        steps=args.opt_steps,
        relaxation=args.opt_relaxation,
        downsample_s=args.opt_downsample_ms / 1000.0,
    )
    print(f"Loaded trajectory log: {log_path}")
    print(f"Saved random trajectory windows to {output_path}")
    print(f"Saved delta x comparison to {delta_x_output_path}")


if __name__ == "__main__":
    main()
