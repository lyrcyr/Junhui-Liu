#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import json
import select
import socket
import sys
import termios
import threading
import time
import tty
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


def format_robot_error(payload):
    if not payload:
        return "UNKNOWN"

    summary = ",".join(payload)
    if len(payload) < 3:
        return summary

    values = {}
    index = 2
    while index + 1 < len(payload):
        values[payload[index]] = payload[index + 1]
        index += 2

    actual_speed = values.get("ACTUAL_TCP_SPEED")
    limit = values.get("LIMIT")
    error_speed = values.get("ERROR_SPEED")
    if actual_speed is None and payload[0] == "TCP_SPEED_LIMIT":
        actual_speed = payload[1]
    if limit is None and payload[0] in ("ADMITTANCE_SPEED_LIMIT", "TCP_SPEED_LIMIT"):
        limit = "0.8"

    details = []
    if actual_speed is not None:
        details.append(f"actual_speed={actual_speed} m/s")
    if limit is not None:
        details.append(f"limit={limit} m/s")
    if error_speed is not None:
        details.append(f"error_speed={error_speed} m/s")

    if details:
        return f"{summary} ({', '.join(details)})"
    return summary


def create_log_file(log_dir):
    log_path = log_dir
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


def create_initial_state_json_file(log_dir):
    return log_dir / "ur7e_initial_state.json"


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


def save_initial_state_json(path, joint_angles, tcp_pose):
    payload = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "joint_angles_rad": {
            name: float(value)
            for name, value in zip(
                [
                    "shoulder_pan",
                    "shoulder_lift",
                    "elbow",
                    "wrist_1",
                    "wrist_2",
                    "wrist_3",
                ],
                joint_angles,
            )
        },
        "tcp_pose": {
            name: float(value)
            for name, value in zip(POSE_NAMES, tcp_pose)
        },
    }
    with path.open("w", encoding="utf-8") as state_file:
        json.dump(payload, state_file, indent=2)
        state_file.write("\n")


def control_force_is_active(control_force, epsilon=1e-9):
    return any(abs(value) > epsilon for value in control_force)


def vector_norm3(values):
    return sum(float(value) * float(value) for value in values[:3]) ** 0.5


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


def close_collection_connection(conn):
    try:
        conn.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass

    try:
        conn.close()
    except OSError:
        pass


def send_stop_command(conn, return_to_initial):
    stop_code = 9999.0 if return_to_initial else 8888.0
    try:
        conn.sendall(f"({stop_code:.1f},0.0,0.0)\n".encode("ascii"))
    except OSError:
        pass


class SpaceKeyWatcher:
    def __init__(self):
        self.enabled = sys.stdin.isatty()
        self.old_settings = None

    def __enter__(self):
        if self.enabled:
            self.old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        else:
            print("stdin is not a TTY; space-key stop is unavailable.")
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.enabled and self.old_settings is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)

    def space_pressed(self):
        if not self.enabled:
            return False
        pressed = False
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], 0)
            if not ready:
                return pressed
            char = sys.stdin.read(1)
            if char == " ":
                pressed = True


def wait_for_script_return_to_initial(args):
    if args.return_wait_s <= 0.0:
        return
    print(
        "Waiting "
        f"{args.return_wait_s:.1f}s for the original URScript return-to-initial sequence..."
    )
    time.sleep(args.return_wait_s)


def wait_for_robot_stop(conn, buffer, return_to_initial, timeout_s=20.0):
    expected_status = "RETURNED_TO_INITIAL" if return_to_initial else "STOPPED_WITHOUT_RETURN"
    deadline = time.monotonic() + timeout_s
    previous_timeout = conn.gettimeout()
    conn.settimeout(0.5)
    try:
        while time.monotonic() < deadline:
            try:
                chunk = conn.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                return buffer, False

            if not chunk:
                return buffer, False

            buffer += chunk
            while b"\n" in buffer:
                raw_line, buffer = buffer.split(b"\n", 1)
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    message_type, payload = parse_robot_line(line)
                except ValueError:
                    print(f"raw | {line}")
                    continue
                if message_type == "status":
                    print(f"UR7e STATUS: {','.join(payload)}")
                    if payload and payload[0] == expected_status:
                        return buffer, True
                elif message_type == "error":
                    print(f"UR7e ERROR: {format_robot_error(payload)}")
                    if return_to_initial:
                        continue
                    return buffer, False
        return buffer, False
    finally:
        conn.settimeout(previous_timeout)


def run_collection_segment(args, server, target_dir, segment_index, key_watcher, initial_saved):
    sender = threading.Thread(target=delayed_send, args=(args,), daemon=True)
    sender.start()

    try:
        conn, peer = server.accept()
    except socket.timeout:
        print("Timed out waiting for UR7e to connect back.")
        return False, initial_saved

    segment_path = target_dir / f"segment_{segment_index:03d}.txt"
    initial_state_path = create_initial_state_file(target_dir)
    initial_state_json_path = create_initial_state_json_file(target_dir)
    buffer = b""
    recording = False
    segment_start = None
    data_count = 0
    frequency_window_count = 0
    frequency_window_start = None
    wait_report_time = 0.0
    last_data_time = time.monotonic()

    print(f"UR7e connected from {peer[0]}:{peer[1]}")
    print("Waiting for nonzero admittance control force...")

    with conn:
        conn.settimeout(0.2)
        try:
            while True:
                if key_watcher.space_pressed():
                    if recording:
                        if args.return_to_initial:
                            print("Space pressed. Stopping this segment and returning to initial pose...")
                        else:
                            print("Space pressed. Stopping this segment without returning to initial pose...")
                        send_stop_command(conn, args.return_to_initial)
                        buffer, stopped = wait_for_robot_stop(
                            conn,
                            buffer,
                            args.return_to_initial,
                        )
                        if stopped and args.return_to_initial:
                            print("UR7e returned to initial pose.")
                        elif stopped:
                            print("UR7e stopped without returning to initial pose.")
                        else:
                            print("Timed out waiting for UR7e to confirm stop.")
                            if args.return_to_initial:
                                wait_for_script_return_to_initial(args)
                        if data_count > 0:
                            print(f"Saved segment {segment_index:03d} to {segment_path}")
                            plot_path = plot_force_torque(segment_path)
                            if plot_path is not None:
                                print(f"Saved force/torque plot to {plot_path}")
                            trajectory_plot_path = plot_tcp_trajectory(segment_path)
                            if trajectory_plot_path is not None:
                                print(f"Saved TCP trajectory plot to {trajectory_plot_path}")
                        return True, initial_saved
                    print("Space pressed before force became active; still waiting.")

                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    if not recording and time.monotonic() - last_data_time > 1.0:
                        print("Waiting for DATA frames from UR7e after calibration...")
                        last_data_time = time.monotonic()
                    continue
                if not chunk:
                    print("UR7e disconnected.")
                    return False, initial_saved

                last_data_time = time.monotonic()
                buffer += chunk
                while b"\n" in buffer:
                    raw_line, buffer = buffer.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue

                    try:
                        message_type, payload = parse_robot_line(line)
                        if message_type == "error":
                            print(f"UR7e ERROR: {format_robot_error(payload)}")
                            buffer, stopped = wait_for_robot_stop(
                                conn,
                                buffer,
                                True,
                            )
                            if stopped:
                                print("UR7e returned to initial pose after safety stop.")
                            else:
                                print("Timed out waiting for UR7e to return after safety stop.")
                            return False, initial_saved
                        if message_type == "status":
                            print(f"UR7e STATUS: {','.join(payload)}")
                            continue
                        if message_type == "init":
                            joint_angles, tcp_pose, _, _ = payload
                            if not initial_saved:
                                save_initial_state(initial_state_path, joint_angles, tcp_pose)
                                save_initial_state_json(
                                    initial_state_json_path,
                                    joint_angles,
                                    tcp_pose,
                                )
                                initial_saved = True
                                print(f"Saved initial state to {initial_state_json_path}")
                            continue

                        (
                            _joint_angles,
                            tcp_pose,
                            calibrated_wrench,
                            _wrench_offset,
                            control_force,
                        ) = payload

                        if not recording:
                            if not control_force_is_active(control_force):
                                now = time.monotonic()
                                if now - wait_report_time >= args.waiting_force_report_s:
                                    print(
                                        "Waiting: "
                                        f"|calibrated F|={vector_norm3(calibrated_wrench):.3f} N "
                                        f"calibrated=({calibrated_wrench[0]:.3f}, "
                                        f"{calibrated_wrench[1]:.3f}, {calibrated_wrench[2]:.3f}) N, "
                                        f"control=({control_force[0]:.3f}, "
                                        f"{control_force[1]:.3f}, {control_force[2]:.3f}) N",
                                        flush=True,
                                    )
                                    wait_report_time = now
                                continue
                            recording = True
                            segment_start = time.monotonic()
                            create_log_file(segment_path)
                            print(
                                f"Control force became nonzero. Recording segment {segment_index:03d}..."
                            )

                        elapsed_time = time.monotonic() - segment_start
                        now = time.monotonic()
                        if frequency_window_start is None:
                            frequency_window_start = now
                        data_count += 1
                        frequency_window_count += 1
                        if frequency_window_count >= FREQUENCY_REPORT_SAMPLES:
                            frequency_window_elapsed = now - frequency_window_start
                            if frequency_window_elapsed > 0.0:
                                actual_frequency = frequency_window_count / frequency_window_elapsed
                                print(
                                    "Admittance recording frequency: "
                                    f"{actual_frequency:.2f} Hz "
                                    f"({1000.0 / actual_frequency:.3f} ms, "
                                    f"samples {data_count})",
                                    flush=True,
                                )
                            frequency_window_count = 0
                            frequency_window_start = now
                        append_log(
                            segment_path,
                            elapsed_time,
                            tcp_pose,
                            calibrated_wrench,
                            control_force,
                        )
                    except ValueError as exc:
                        print(f"raw | {line}")
                        print(f"parse error: {exc}")
        except KeyboardInterrupt:
            if args.return_to_initial:
                print("\nCtrl+C pressed. Requesting UR7e return to initial pose...")
            else:
                print("\nCtrl+C pressed. Requesting UR7e stop without returning to initial pose...")
            send_stop_command(conn, args.return_to_initial)
            buffer, stopped = wait_for_robot_stop(conn, buffer, args.return_to_initial)
            if stopped and args.return_to_initial:
                print("UR7e returned to initial pose.")
            elif stopped:
                print("UR7e stopped without returning to initial pose.")
            else:
                print("Timed out waiting for UR7e to confirm stop.")
                close_collection_connection(conn)
                if args.return_to_initial:
                    wait_for_script_return_to_initial(args)
            return False, initial_saved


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
    parser.add_argument(
        "--log-dir",
        default=str(SCRIPT_DIR.parent / "goal_inference_module2" / "data" / "raw_admittance"),
    )
    parser.add_argument(
        "--target-id",
        default=None,
        help="Folder name for one target-point collection run.",
    )
    parser.add_argument(
        "--waiting-force-report-s",
        type=float,
        default=1.0,
        help="Print force diagnostics this often while waiting for nonzero control force.",
    )
    parser.add_argument(
        "--return-wait-s",
        type=float,
        default=3.0,
        help=(
            "Seconds to wait after SPACE/Ctrl+C while the unchanged URScript "
            "does its built-in movej(initial_q) return."
        ),
    )
    parser.add_argument(
        "--no-return-to-initial",
        dest="return_to_initial",
        action="store_false",
        help="Stop each segment in place instead of returning UR7e to the segment initial pose.",
    )
    parser.set_defaults(return_to_initial=True)
    args = parser.parse_args()

    session_stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    target_id = args.target_id or f"target_{session_stamp}"
    target_dir = Path(args.log_dir) / target_id
    target_dir.mkdir(parents=True, exist_ok=True)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.listen_host, args.listen_port))
        server.listen(1)
        server.settimeout(args.accept_timeout)

        print(f"Listening on {args.listen_host}:{args.listen_port}")
        print(f"Target folder: {target_dir}")
        print("Flow: wait for nonzero control force -> record -> press SPACE to end segment.")
        if args.return_to_initial:
            print("After SPACE, UR7e returns to initial pose, then the next segment starts.")
        else:
            print("After SPACE, UR7e stops in place, then the next segment starts.")
        print("Press Ctrl+C to exit the collection program.")

        segment_index = 0
        initial_saved = False
        with SpaceKeyWatcher() as key_watcher:
            while True:
                completed, initial_saved = run_collection_segment(
                    args,
                    server,
                    target_dir,
                    segment_index,
                    key_watcher,
                    initial_saved,
                )
                if not completed:
                    print("Stopping collection because the current segment did not complete.")
                    return
                segment_index += 1
                print(f"Ready for next segment: segment_{segment_index:03d}.txt")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
