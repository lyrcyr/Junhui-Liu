"""Preprocess UR7e force/position logs into training npz trajectories.

The log files are sampled around 400 Hz.  This script resamples each session to
100 Hz and stores matching 3-D optimized force command and actual TCP position
arrays for intent_diffusion_xPrediction training.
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
DEFAULT_OUTPUT_DIR = "data/logs_100hz_processed"


def parse_time_s(value):
    """Parse the log's seconds:milliseconds timestamp into seconds."""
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
    raw_force = np.asarray(
        [[row["fx_N"], row["fy_N"], row["fz_N"]] for row in rows],
        dtype=np.float64,
    )
    control_force = np.asarray(
        [[row["control_fx_N"], row["control_fy_N"], row["control_fz_N"]] for row in rows],
        dtype=np.float64,
    )
    position = np.asarray(
        [[row["tcp_x_m"], row["tcp_y_m"], row["tcp_z_m"]] for row in rows],
        dtype=np.float64,
    )

    return time_s, raw_force, control_force, position


def unique_monotonic(time_s, *arrays):
    """Keep strictly increasing timestamps and matching array rows."""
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


def make_target_time(time_s, rate_hz):
    dt = 1.0 / float(rate_hz)
    start = time_s[0]
    stop = time_s[-1]
    return np.arange(start, stop + dt * 0.5, dt, dtype=np.float64)


def preprocess_log(
    path,
    output_dir,
    sample_rate_hz,
    min_length,
):
    time_s, raw_force, control_force, position = load_log_csv(path)
    time_s, raw_force, control_force, position = unique_monotonic(
        time_s, raw_force, control_force, position
    )

    if len(time_s) < min_length:
        print(f"Skip {path}: length {len(time_s)} < min_length {min_length}")
        return None

    target_time = make_target_time(time_s, sample_rate_hz)
    force_100hz = resample_array(time_s, control_force, target_time).astype(np.float32)
    traj_100hz = resample_array(time_s, position, target_time)
    traj_100hz = traj_100hz.astype(np.float32)

    if len(target_time) < min_length:
        print(f"Skip {path}: resampled length {len(target_time)} < min_length {min_length}")
        return None

    session_name = os.path.basename(os.path.dirname(path))
    output_path = os.path.join(output_dir, f"{session_name}.npz")
    os.makedirs(output_dir, exist_ok=True)
    np.savez_compressed(
        output_path,
        force=force_100hz,
        traj=traj_100hz,
        time_s=target_time.astype(np.float32),
        sample_rate_hz=np.asarray(sample_rate_hz, dtype=np.float32),
        force_source=np.asarray("control"),
        source_file=np.asarray(path),
        source_start=np.asarray(0, dtype=np.int64),
        source_end=np.asarray(len(time_s), dtype=np.int64),
    )
    print(
        f"Saved {output_path}: force {force_100hz.shape}, traj {traj_100hz.shape}, "
        f"{sample_rate_hz:g} Hz"
    )
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Convert UR7e logs to 100 Hz 3-D force/position training npz files."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-rate-hz", type=float, default=100.0)
    parser.add_argument("--min-length", type=int, default=30)
    args = parser.parse_args()

    paths = sorted(glob.glob(args.input))
    if not paths:
        raise FileNotFoundError(f"No log files matched: {args.input}")

    saved = []
    for path in paths:
        result = preprocess_log(
            path=path,
            output_dir=args.output_dir,
            sample_rate_hz=args.sample_rate_hz,
            min_length=args.min_length,
        )
        if result is not None:
            saved.append(result)

    print(f"Saved {len(saved)} log trajectories.")


if __name__ == "__main__":
    main()
