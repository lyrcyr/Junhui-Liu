#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import socket
import threading
import time
from pathlib import Path


WRENCH_NAMES = ["fx", "fy", "fz", "tx", "ty", "tz"]
CONTROL_FORCE_NAMES = ["control_fx", "control_fy", "control_fz"]
POSE_NAMES = ["tcp_x_m", "tcp_y_m", "tcp_z_m", "tcp_rx_rad", "tcp_ry_rad", "tcp_rz_rad"]
FREQUENCY_REPORT_SAMPLES = 400
SCRIPT_DIR = Path(__file__).resolve().parent


def parse_robot_line(line):
    parts = [item.strip() for item in line.split(",")]
    if not parts:
        raise ValueError("empty line")

    if parts[0] == "ERROR":
        return "error", parts[1:]

    if parts[0] == "STATUS":
        return "status", parts[1:]

    if parts[0] not in ("DATA", "INIT"):
        raise ValueError(f"unknown message type: {parts[0]}")

    values = [float(value) for value in parts[1:]]
    if parts[0] == "INIT":
        if len(values) != 24:
            raise ValueError(f"expected 24 INIT values, got {len(values)}")
        return "init", (values[:6], values[6:12], values[12:18], values[18:24])

    if len(values) != 27:
        raise ValueError(f"expected 27 DATA values, got {len(values)}")

    return "data", (
        values[:6],
        values[6:12],
        values[12:18],
        values[18:24],
        values[24:27],
    )


def create_log_file(log_dir):
    log_path = log_dir / "ur7e_joint_force.txt"
    with log_path.open("w", encoding="utf-8") as log_file:
        columns = [
            "time_s_ms",
            "tcp_x_m",
            "tcp_y_m",
            "tcp_z_m",
            "fx_N",
            "fy_N",
            "fz_N",
            "tx_Nm",
            "ty_Nm",
            "tz_Nm",
            "control_fx_N",
            "control_fy_N",
            "control_fz_N",
        ]
        log_file.write(",".join(columns) + "\n")
    return log_path


def create_initial_state_file(log_dir):
    return log_dir / "ur7e_initial_state.txt"


def save_initial_state(path, joint_angles, tcp_pose):
    with path.open("w", encoding="utf-8") as state_file:
        state_file.write("name,value\n")
        for name, value in zip(
            [
                "shoulder_pan_rad",
                "shoulder_lift_rad",
                "elbow_rad",
                "wrist_1_rad",
                "wrist_2_rad",
                "wrist_3_rad",
            ],
            joint_angles,
        ):
            state_file.write(f"{name},{value:.9f}\n")

        for name, value in zip(POSE_NAMES, tcp_pose):
            state_file.write(f"{name},{value:.9f}\n")


def format_elapsed_time(elapsed_time):
    total_ms = int(round(elapsed_time * 1000.0))
    seconds = total_ms // 1000
    milliseconds = total_ms % 1000
    return f"{seconds}:{milliseconds:03d}"


def parse_elapsed_time(value):
    if ":" in value:
        seconds, milliseconds = value.split(":", 1)
        return int(seconds) + int(milliseconds) / 1000.0
    return float(value)


def append_log(
    log_path,
    elapsed_time,
    tcp_pose,
    calibrated_wrench,
    control_force,
):
    values = (
        [format_elapsed_time(elapsed_time)]
        + tcp_pose[:3]
        + calibrated_wrench
        + control_force
    )
    line = ",".join(
        value if isinstance(value, str) else f"{value:.9f}" for value in values
    )
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(line + "\n")


def plot_force_torque(log_path):
    times = []
    series = {name: [] for name in ["fx", "fy", "fz"] + CONTROL_FORCE_NAMES}

    with log_path.open("r", encoding="utf-8", newline="") as log_file:
        reader = csv.DictReader(log_file)
        first_timestamp = None
        for row in reader:
            if "time_s_ms" in row and row["time_s_ms"]:
                times.append(parse_elapsed_time(row["time_s_ms"]))
            elif "time_s" in row and row["time_s"]:
                times.append(float(row["time_s"]))
            else:
                timestamp = dt.datetime.fromisoformat(row["timestamp"])
                if first_timestamp is None:
                    first_timestamp = timestamp
                times.append((timestamp - first_timestamp).total_seconds())

            series["fx"].append(float(row["fx_N"]))
            series["fy"].append(float(row["fy_N"]))
            series["fz"].append(float(row["fz_N"]))
            series["control_fx"].append(float(row.get("control_fx_N", 0.0)))
            series["control_fy"].append(float(row.get("control_fy_N", 0.0)))
            series["control_fz"].append(float(row.get("control_fz_N", 0.0)))

    if not times:
        print("No logged samples, skip plotting.")
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, skip plotting.")
        return None

    plot_items = [
        ("fx", "Force X", "N"),
        ("fy", "Force Y", "N"),
        ("fz", "Force Z", "N"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("UR7e TCP Force")

    for axis, (name, title, unit) in zip(axes, plot_items):
        axis.plot(times, series[name], linewidth=1.1, label="calibrated")
        control_name = f"control_{name}"
        if control_name in series:
            axis.plot(times, series[control_name], linewidth=1.0, label="control")
            axis.legend(loc="best")
        axis.set_title(title)
        axis.set_ylabel(unit)
        axis.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()

    plot_path = log_path.with_suffix(".png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def plot_tcp_trajectory(log_path):
    times = []
    tcp_x = []
    tcp_y = []
    tcp_z = []

    with log_path.open("r", encoding="utf-8", newline="") as log_file:
        reader = csv.DictReader(log_file)
        if not {"tcp_x_m", "tcp_y_m", "tcp_z_m"}.issubset(reader.fieldnames or []):
            print("TCP pose columns are not available, skip trajectory plot.")
            return None

        for row in reader:
            times.append(parse_elapsed_time(row["time_s_ms"]))
            tcp_x.append(float(row["tcp_x_m"]))
            tcp_y.append(float(row["tcp_y_m"]))
            tcp_z.append(float(row["tcp_z_m"]))

    if not times:
        print("No logged samples, skip trajectory plot.")
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, skip trajectory plot.")
        return None

    fig = plt.figure(figsize=(15, 8))
    axis_3d = fig.add_subplot(2, 3, 1, projection="3d")
    axis_3d.plot(tcp_x, tcp_y, tcp_z, linewidth=1.2)
    axis_3d.scatter(tcp_x[0], tcp_y[0], tcp_z[0], label="start", s=24)
    axis_3d.scatter(tcp_x[-1], tcp_y[-1], tcp_z[-1], label="end", s=24)
    axis_3d.set_title("TCP Trajectory")
    axis_3d.set_xlabel("X (m)")
    axis_3d.set_ylabel("Y (m)")
    axis_3d.set_zlabel("Z (m)")
    axis_3d.legend(loc="best")

    axis_xy = fig.add_subplot(2, 3, 2)
    axis_xy.plot(tcp_x, tcp_y, linewidth=1.2)
    axis_xy.scatter(tcp_x[0], tcp_y[0], label="start", s=24)
    axis_xy.scatter(tcp_x[-1], tcp_y[-1], label="end", s=24)
    axis_xy.set_title("TCP XY Projection")
    axis_xy.set_xlabel("X (m)")
    axis_xy.set_ylabel("Y (m)")
    axis_xy.grid(True, alpha=0.3)
    axis_xy.axis("equal")
    axis_xy.legend(loc="best")

    axes = [
        (fig.add_subplot(2, 3, 3), tcp_x, "TCP X", "m"),
        (fig.add_subplot(2, 3, 4), tcp_y, "TCP Y", "m"),
        (fig.add_subplot(2, 3, 5), tcp_z, "TCP Z", "m"),
    ]
    for axis, values, title, unit in axes:
        axis.plot(times, values, linewidth=1.1)
        axis.set_title(title)
        axis.set_xlabel("Time (s)")
        axis.set_ylabel(unit)
        axis.grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = log_path.with_name(log_path.stem + "_trajectory.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def send_urscript(robot_ip, robot_port, script_path):
    script = script_path.read_bytes()
    if not script.endswith(b"\n"):
        script += b"\n"

    with socket.create_connection((robot_ip, robot_port), timeout=5.0) as sock:
        sock.sendall(script)
        sock.shutdown(socket.SHUT_WR)
        time.sleep(0.2)


def delayed_send(args):
    time.sleep(args.send_delay)
    print(
        f"Sending {args.script} to UR7e at {args.robot_ip}:{args.robot_port} ...",
        flush=True,
    )
    send_urscript(args.robot_ip, args.robot_port, Path(args.script))
    print("URScript sent. Waiting for UR7e to connect back...", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Send an admittance-control URScript to UR7e and log calibrated TCP force/torque."
    )
    parser.add_argument("--robot-ip", default="192.168.56.101", help="UR7e IP address")
    parser.add_argument("--robot-port", type=int, default=30002)
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=50002)
    parser.add_argument(
        "--script",
        default=str(SCRIPT_DIR / "ur7e_send_joint_angles.script"),
    )
    parser.add_argument("--send-delay", type=float, default=0.5)
    parser.add_argument("--accept-timeout", type=float, default=15.0)
    parser.add_argument("--log-dir", default="logs/admittance_collection")
    args = parser.parse_args()

    sender = threading.Thread(target=delayed_send, args=(args,), daemon=True)
    session_stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(args.log_dir) / f"ur7e_session_{session_stamp}"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = create_log_file(log_dir)
    initial_state_path = create_initial_state_file(log_dir)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.listen_host, args.listen_port))
        server.listen(1)
        server.settimeout(args.accept_timeout)

        print(f"Listening on {args.listen_host}:{args.listen_port}")
        print(f"Saving data to {log_path}")
        print(f"Initial state will be saved to {initial_state_path}")
        print("Per-sample force/pose printing is disabled; only errors are shown.")
        sender.start()

        try:
            conn, peer = server.accept()
        except socket.timeout:
            print()
            print("Timed out waiting for UR7e to connect back.")
            print("Check robot power, Remote Control mode, and TCP reachability.")
            return

        log_start = time.monotonic()
        try:
            with conn:
                print(f"UR7e connected from {peer[0]}:{peer[1]}")
                print("URScript handles initial force zeroing and admittance control.")
                buffer = b""
                data_count = 0
                frequency_window_count = 0
                frequency_window_start = None

                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        print("UR7e disconnected.")
                        return

                    buffer += chunk
                    while b"\n" in buffer:
                        raw_line, buffer = buffer.split(b"\n", 1)
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue

                        try:
                            message_type, payload = parse_robot_line(line)
                            if message_type == "error":
                                print()
                                print(f"UR7e ERROR: {','.join(payload)}")
                                return

                            if message_type == "status":
                                print(f"UR7e STATUS: {','.join(payload)}")
                                continue

                            if message_type == "init":
                                joint_angles, tcp_pose, calibrated_wrench, wrench_offset = payload
                                save_initial_state(
                                    initial_state_path, joint_angles, tcp_pose
                                )
                                print(f"Saved initial state to {initial_state_path}")
                                log_start = time.monotonic()
                                data_count = 0
                                frequency_window_count = 0
                                frequency_window_start = None
                                continue

                            (
                                joint_angles,
                                tcp_pose,
                                calibrated_wrench,
                                wrench_offset,
                                control_force,
                            ) = payload
                            elapsed_time = time.monotonic() - log_start
                            now = time.monotonic()
                            if frequency_window_start is None:
                                frequency_window_start = now
                            data_count += 1
                            frequency_window_count += 1
                            if frequency_window_count >= FREQUENCY_REPORT_SAMPLES:
                                frequency_window_elapsed = now - frequency_window_start
                                if frequency_window_elapsed > 0.0:
                                    actual_frequency = (
                                        frequency_window_count / frequency_window_elapsed
                                    )
                                    print(
                                        "Admittance frequency: "
                                        f"{actual_frequency:.2f} Hz "
                                        f"({1000.0 / actual_frequency:.3f} ms, "
                                        f"samples {data_count})",
                                        flush=True,
                                    )
                                frequency_window_count = 0
                                frequency_window_start = now
                            append_log(
                                log_path,
                                elapsed_time,
                                tcp_pose,
                                calibrated_wrench,
                                control_force,
                            )
                        except ValueError as exc:
                            print(f"raw | {line}")
                            print(f"parse error: {exc}")
        finally:
            print(f"Saved data to {log_path}")
            plot_path = plot_force_torque(log_path)
            if plot_path is not None:
                print(f"Saved force/torque plot to {plot_path}")
            trajectory_plot_path = plot_tcp_trajectory(log_path)
            if trajectory_plot_path is not None:
                print(f"Saved TCP trajectory plot to {trajectory_plot_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
