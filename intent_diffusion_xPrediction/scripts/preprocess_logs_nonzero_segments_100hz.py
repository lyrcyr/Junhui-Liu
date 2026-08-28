"""Split UR7e logs into 100 Hz sub-trajectories with nonzero 3-D force.

Rows whose control force is exactly zero on all three axes are removed.  The
remaining continuous nonzero runs are saved as independent sub-trajectories
under one folder per source session.
"""

import argparse
import csv
import glob
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np


DEFAULT_INPUT = "../logs/admittance_collection/ur7e_session_*/ur7e_joint_force.txt"
DEFAULT_OUTPUT_DIR = "data/logs_100hz_nonzero_segments"


def parse_time_s(value):
    if ":" not in value:
        return float(value)
    seconds, millis = value.split(":", 1)
    return float(seconds) + float(millis) / 1000.0


def load_log_csv(path):
    with open(path, "r", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    if not rows:
        raise ValueError(f"{path} is empty")

    time_s = np.asarray([parse_time_s(row["time_s_ms"]) for row in rows], dtype=np.float64)
    control_force = np.asarray(
        [[row["control_fx_N"], row["control_fy_N"], row["control_fz_N"]] for row in rows],
        dtype=np.float64,
    )
    position = np.asarray(
        [[row["tcp_x_m"], row["tcp_y_m"], row["tcp_z_m"]] for row in rows],
        dtype=np.float64,
    )
    return time_s, control_force, position


def unique_monotonic(time_s, *arrays):
    order = np.argsort(time_s, kind="stable")
    sorted_time = time_s[order]
    keep_sorted = np.concatenate(([True], np.diff(sorted_time) > 0.0))
    keep_order = order[keep_sorted]
    return (time_s[keep_order],) + tuple(array[keep_order] for array in arrays)


def make_nonzero_runs(force, zero_eps):
    if zero_eps <= 0.0:
        nonzero = np.any(force != 0.0, axis=1)
    else:
        nonzero = np.any(np.abs(force) > zero_eps, axis=1)

    padded = np.concatenate(([False], nonzero, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def make_target_time(time_s, rate_hz):
    dt = 1.0 / float(rate_hz)
    return np.arange(time_s[0], time_s[-1] + dt * 0.5, dt, dtype=np.float64)


def resample_array(time_s, array, target_time):
    columns = [
        np.interp(target_time, time_s, array[:, axis])
        for axis in range(array.shape[1])
    ]
    return np.stack(columns, axis=1)


def split_resampled_nonzero(time_s, force, traj, zero_eps):
    """Apply a final zero-force cleanup after interpolation."""
    runs = make_nonzero_runs(force, zero_eps)
    return [
        (time_s[start:end], force[start:end], traj[start:end])
        for start, end in runs
    ]


def save_segment(
    output_dir,
    session_name,
    segment_index,
    source_path,
    source_start,
    source_end,
    time_s,
    force,
    traj,
    sample_rate_hz,
):
    session_dir = os.path.join(output_dir, session_name)
    os.makedirs(session_dir, exist_ok=True)
    output_path = os.path.join(session_dir, f"segment_{segment_index:03d}.npz")
    np.savez_compressed(
        output_path,
        force=force.astype(np.float32),
        traj=traj.astype(np.float32),
        time_s=time_s.astype(np.float32),
        sample_rate_hz=np.asarray(sample_rate_hz, dtype=np.float32),
        force_source=np.asarray("control"),
        segment_mode=np.asarray("continuous_nonzero_control_force"),
        source_file=np.asarray(source_path),
        source_start=np.asarray(source_start, dtype=np.int64),
        source_end=np.asarray(source_end, dtype=np.int64),
    )
    print(
        f"Saved {output_path}: force={force.shape}, traj={traj.shape}, "
        f"source=[{source_start}, {source_end})"
    )
    return output_path


def preprocess_log(path, output_dir, sample_rate_hz, min_length, zero_eps):
    time_s, force, traj = load_log_csv(path)
    time_s, force, traj = unique_monotonic(time_s, force, traj)
    session_name = os.path.basename(os.path.dirname(path))

    saved = []
    raw_runs = make_nonzero_runs(force, zero_eps)
    for raw_segment_index, (start, end) in enumerate(raw_runs, start=1):
        if end - start < 2:
            continue
        run_time = time_s[start:end]
        run_force = force[start:end]
        run_traj = traj[start:end]

        target_time = make_target_time(run_time, sample_rate_hz)
        force_100hz = resample_array(run_time, run_force, target_time).astype(np.float32)
        traj_100hz = resample_array(run_time, run_traj, target_time).astype(np.float32)

        final_segments = split_resampled_nonzero(
            target_time,
            force_100hz,
            traj_100hz,
            zero_eps,
        )
        for final_time, final_force, final_traj in final_segments:
            if len(final_force) < min_length:
                continue
            saved.append(
                save_segment(
                    output_dir=output_dir,
                    session_name=session_name,
                    segment_index=len(saved) + 1,
                    source_path=path,
                    source_start=start,
                    source_end=end,
                    time_s=final_time,
                    force=final_force,
                    traj=final_traj,
                    sample_rate_hz=sample_rate_hz,
                )
            )

    print(
        f"{session_name}: raw nonzero runs={len(raw_runs)}, "
        f"saved segments={len(saved)}"
    )
    return saved


def main():
    parser = argparse.ArgumentParser(
        description="Split UR7e logs into 100 Hz nonzero-force sub-trajectories."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-rate-hz", type=float, default=100.0)
    parser.add_argument("--min-length", type=int, default=30)
    parser.add_argument(
        "--zero-eps",
        type=float,
        default=0.0,
        help="Treat all three force axes as zero when abs(force) <= zero-eps.",
    )
    args = parser.parse_args()

    paths = sorted(glob.glob(args.input))
    if not paths:
        raise FileNotFoundError(f"No log files matched: {args.input}")

    total = 0
    for path in paths:
        total += len(
            preprocess_log(
                path=path,
                output_dir=args.output_dir,
                sample_rate_hz=args.sample_rate_hz,
                min_length=args.min_length,
                zero_eps=args.zero_eps,
            )
        )
    print(f"Saved {total} nonzero-force sub-trajectories.")


if __name__ == "__main__":
    main()
