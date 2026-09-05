#!/usr/bin/env python3
import argparse
import math
import json
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml


RUNTIME_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = RUNTIME_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from admittance_data_collection.run_ur7e_joint_angle_stream import (  # noqa: E402
    close_collection_connection,
    format_robot_error,
    parse_robot_line,
    send_urscript,
    send_stop_command,
    wait_for_robot_stop,
)
from shared_autonomy_runtime.scripts.plot_online_session import plot_session  # noqa: E402
from shared_autonomy_runtime.src.authority_arbitration import AuthorityArbitrator  # noqa: E402
from shared_autonomy_runtime.src.goal_commit import (  # noqa: E402
    HumanReleaseDetector,
    unique_top_belief,
)
from shared_autonomy_runtime.src.inference_pipeline import InferencePipeline  # noqa: E402
from shared_autonomy_runtime.src.module3_policy import (  # noqa: E402
    ActivePlan,
    AsyncModule3Worker,
    Module3Policy,
    Module3Task,
)
from shared_autonomy_runtime.src.realtime_buffer import RealtimeBuffer  # noqa: E402
from shared_autonomy_runtime.src.runtime_state import RuntimeState, RuntimeStateMachine  # noqa: E402
from shared_autonomy_runtime.src.session_logger import SessionLogger  # noqa: E402


EXPECTED_ADMITTANCE_SAFETY = {
    "max_command_linear_speed": "1.0",
    "max_admittance_displacement": "0.8",
    "tcp_speed_limit": "1.0",
    "stop_acceleration": "0.25",
    "return_delay_s": "0.0",
}


def load_yaml(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return WORKSPACE_ROOT / path


def configured_candidate_goals(cfg, dry_run=False):
    goals = cfg["candidate_goals"]["goals"]
    missing = [goal.get("id", f"goal_{index}") for index, goal in enumerate(goals) if goal.get("position") is None]
    if missing:
        if dry_run and cfg.get("dry_run", {}).get("allow_synthetic_goals", False):
            return cfg["dry_run"]["synthetic_goals"], True
        raise ValueError("Candidate goal positions are not configured.")
    return goals, False


def force_is_active(force, epsilon):
    return float(np.linalg.norm(force)) > float(epsilon)


def fresh_human_window_steps(cfg):
    runtime_cfg = cfg["runtime"]
    sample_rate_hz = float(runtime_cfg.get("sample_rate_hz", 100.0))
    fresh_window_ms = cfg.get("override", {}).get("fresh_human_window_ms")
    if fresh_window_ms is None:
        return int(runtime_cfg["history_steps"])
    return max(1, int(round(float(fresh_window_ms) * sample_rate_hz / 1000.0)))


def check_admittance_script_safety(script_path):
    script_path = resolve(script_path)
    text = script_path.read_text(encoding="utf-8")
    checks = {
        "max_command_linear_speed": "max_command_linear_speed = 1.0",
        "max_admittance_displacement": "max_admittance_displacement = 0.8",
        "tcp_speed_limit": "tcp_speed_limit = 1.0",
        "stop_acceleration": "stop_acceleration = 0.25",
    }
    missing = [name for name, needle in checks.items() if needle not in text]
    if missing:
        raise ValueError(
            "Selected admittance URScript safety profile differs from the expected "
            f"stage-one profile: {', '.join(missing)}."
        )
    if "RETURNING_TO_INITIAL_AFTER_" in text or "sleep(3.0)" in text:
        raise ValueError("Selected admittance URScript still contains a delayed return-to-initial sequence.")
    return script_path


def validate_online_config(cfg):
    runtime_cfg = cfg["runtime"]
    module1_cfg = load_yaml(resolve(cfg["module1"]["config"]))
    module2_cfg = load_yaml(resolve(cfg["module2"]["config"]))
    module3_cfg = None
    if cfg.get("module3", {}).get("enabled", False):
        module3_cfg = load_yaml(resolve(cfg["module3"]["config"]))

    module1_hist_len = int(module1_cfg["data"]["hist_len"])
    module1_pred_len = int(module1_cfg["data"]["pred_len"])
    module1_sample_interval_ms = float(module1_cfg["data"].get("sample_interval_ms", 10.0))
    expected_sample_rate_hz = 1000.0 / module1_sample_interval_ms
    runtime_sample_rate_hz = float(runtime_cfg.get("sample_rate_hz", expected_sample_rate_hz))
    runtime_history_steps = int(runtime_cfg["history_steps"])
    fresh_window_ms = float(cfg.get("override", {}).get("fresh_human_window_ms", 0.0))
    expected_fresh_window_ms = module1_hist_len * module1_sample_interval_ms

    mismatches = []
    if runtime_history_steps != module1_hist_len:
        mismatches.append(
            f"runtime.history_steps={runtime_history_steps} but Module1 hist_len={module1_hist_len}"
        )
    if not math.isclose(runtime_sample_rate_hz, expected_sample_rate_hz, rel_tol=0.0, abs_tol=1.0e-6):
        mismatches.append(
            "runtime.sample_rate_hz="
            f"{runtime_sample_rate_hz:g} but Module1 sample_interval_ms={module1_sample_interval_ms:g} "
            f"implies {expected_sample_rate_hz:g} Hz"
        )
    if fresh_window_ms and not math.isclose(fresh_window_ms, expected_fresh_window_ms, rel_tol=0.0, abs_tol=1.0e-6):
        mismatches.append(
            "override.fresh_human_window_ms="
            f"{fresh_window_ms:g} but Module1 history window is {expected_fresh_window_ms:g} ms"
        )
    if module3_cfg is not None:
        module3_sample_rate_hz = float(module3_cfg["data"].get("sample_rate", runtime_sample_rate_hz))
        module3_hist_len = int(module3_cfg["data"]["hist_len"])
        retained_tcp_steps = runtime_history_steps * 4 + 1
        if not math.isclose(module3_sample_rate_hz, runtime_sample_rate_hz, rel_tol=0.0, abs_tol=1.0e-6):
            mismatches.append(
                f"Module3 sample_rate={module3_sample_rate_hz:g} but runtime.sample_rate_hz={runtime_sample_rate_hz:g}"
            )
        if retained_tcp_steps < module3_hist_len + 1:
            mismatches.append(
                "RealtimeBuffer retains "
                f"{retained_tcp_steps} TCP samples but Module3 needs hist_len+1={module3_hist_len + 1}"
            )

    module2_module1_cfg = module2_cfg.get("goal_inference", {}).get("module1", {})
    module2_window_cfg = module2_cfg.get("window_sampling", {})
    module2_checks = [
        ("goal_inference.module1.history_steps", module2_module1_cfg.get("history_steps"), module1_hist_len),
        ("goal_inference.module1.prediction_steps", module2_module1_cfg.get("prediction_steps"), module1_pred_len),
        ("goal_inference.module1.sample_interval_ms", module2_module1_cfg.get("sample_interval_ms"), module1_sample_interval_ms),
        ("window_sampling.history_steps", module2_window_cfg.get("history_steps"), module1_hist_len),
    ]
    for name, actual, expected in module2_checks:
        if actual is None:
            mismatches.append(f"module2 {name} is missing; expected {expected:g}")
            continue
        actual_float = float(actual)
        expected_float = float(expected)
        if not math.isclose(actual_float, expected_float, rel_tol=0.0, abs_tol=1.0e-6):
            mismatches.append(f"module2 {name}={actual:g} but Module1 expects {expected:g}")

    scorer_cfg = module2_cfg.get("goal_inference", {}).get("scorer", {})
    expected_scorer_input = 6
    scorer_input = scorer_cfg.get("input_dim")
    if scorer_input is not None and int(scorer_input) != expected_scorer_input:
        mismatches.append(
            f"module2 scorer.input_dim={scorer_input} but future-relative Module2 input requires 6"
        )

    if mismatches:
        raise ValueError("Online config parameter mismatch:\n- " + "\n- ".join(mismatches))


class RobotAdmittanceWorker:
    def __init__(self, cfg, realtime_buffer, stop_event):
        self.cfg = cfg
        self.buffer = realtime_buffer
        self.stop_event = stop_event
        self.conn = None
        self.recv_buffer = b""
        self.initial_joint_angles = None
        self.initial_tcp_pose = None
        self.last_status = None
        self.stopped = False
        self.error = None
        self.return_status_seen = False
        self.thread = threading.Thread(target=self.run, name="robot-admittance-worker", daemon=True)

    def start(self):
        self.thread.start()

    def join(self, timeout=None):
        self.thread.join(timeout=timeout)

    def stop(self):
        self.stop_event.set()
        if self.conn is not None:
            send_stop_command(self.conn, self.cfg["robot"].get("return_to_initial", True))

    def run(self):
        robot_cfg = self.cfg["robot"]
        script_path = check_admittance_script_safety(robot_cfg["script"])
        print(
            "Safety profile: admittance-only control, "
            "speed/displacement/TCP-speed limits match previous protection; "
            "exit returns directly with movej(initial_q).",
            flush=True,
        )
        args = argparse.Namespace(
            robot_ip=robot_cfg["robot_ip"],
            robot_port=int(robot_cfg["robot_port"]),
            script=str(script_path),
            send_delay=float(robot_cfg.get("send_delay_s", 0.5)),
        )
        sender = threading.Thread(target=self._delayed_send, args=(args,), daemon=True)

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listen_host = robot_cfg.get("listen_host", "0.0.0.0")
            listen_port = int(robot_cfg["listen_port"])
            try:
                server.bind((listen_host, listen_port))
            except OSError as exc:
                self.error = (
                    f"Failed to bind runtime listener on {listen_host}:{listen_port}: "
                    f"{exc.__class__.__name__}: {exc}. "
                    "Another process is probably already using this port."
                )
                print(self.error, flush=True)
                self.stop_event.set()
                return
            server.listen(1)
            server.settimeout(float(robot_cfg.get("connect_timeout_s", 30.0)))
            sender.start()

            conn = None
            peer = None
            while not self.stop_event.is_set():
                try:
                    conn, peer = server.accept()
                    break
                except socket.timeout:
                    if self.error is not None:
                        return
                    raise
            if conn is None:
                return
            self.conn = conn
            print(f"UR7e connected from {peer[0]}:{peer[1]}", flush=True)
            conn.settimeout(0.2)
            start_time = time.monotonic()
            observer_period_s = 1.0 / float(self.cfg["runtime"].get("sample_rate_hz", 100.0))
            next_observer_elapsed = 0.0
            while not self.stop_event.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                self.recv_buffer += chunk
                while b"\n" in self.recv_buffer:
                    raw_line, self.recv_buffer = self.recv_buffer.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    message_type, payload = parse_robot_line(line)
                    if message_type == "error":
                        print(f"UR7e ERROR: {format_robot_error(payload)}", flush=True)
                        self.stop_event.set()
                        break
                    if message_type == "status":
                        self.last_status = ",".join(payload)
                        print(f"UR7e STATUS: {self.last_status}", flush=True)
                        expected_status = (
                            "RETURNED_TO_INITIAL"
                            if robot_cfg.get("return_to_initial", True)
                            else "STOPPED_WITHOUT_RETURN"
                        )
                        if payload and payload[0] == expected_status:
                            self.stopped = True
                            self.return_status_seen = True
                            self.stop_event.set()
                            break
                        continue
                    if message_type == "init":
                        joint_angles, tcp_pose, _calibrated_wrench, _wrench_offset = payload
                        self.initial_joint_angles = joint_angles
                        self.initial_tcp_pose = tcp_pose
                        print(
                            "UR7e initial TCP: "
                            f"x={tcp_pose[0]:.6f}, y={tcp_pose[1]:.6f}, z={tcp_pose[2]:.6f}",
                            flush=True,
                        )
                        continue
                    if message_type != "data":
                        continue
                    _joint_angles, tcp_pose, _calibrated_wrench, _wrench_offset, control_force = payload
                    now = time.monotonic()
                    elapsed_time = now - start_time
                    if elapsed_time + 1.0e-9 >= next_observer_elapsed:
                        self.buffer.append(
                            now,
                            tcp_position=tcp_pose[:3],
                            force=control_force,
                            elapsed_time=elapsed_time,
                        )
                        while next_observer_elapsed <= elapsed_time:
                            next_observer_elapsed += observer_period_s
        finally:
            if self.conn is not None:
                if self.return_status_seen:
                    print("UR7e return already confirmed; closing worker.", flush=True)
                    close_collection_connection(self.conn)
                else:
                    print("Requesting UR7e stop and return-to-initial sequence...", flush=True)
                    send_stop_command(self.conn, robot_cfg.get("return_to_initial", True))
                    self.recv_buffer, stopped = wait_for_robot_stop(
                        self.conn,
                        self.recv_buffer,
                        robot_cfg.get("return_to_initial", True),
                        timeout_s=float(robot_cfg.get("return_timeout_s", 20.0)),
                    )
                    self.stopped = stopped
                    if stopped:
                        print("UR7e stop/return confirmed.", flush=True)
                    else:
                        print("Timed out waiting for UR7e stop/return confirmation.", flush=True)
                    close_collection_connection(self.conn)
            self.stop_event.set()
            server.close()

    def _delayed_send(self, args):
        time.sleep(args.send_delay)
        try:
            print(
                f"Sending {args.script} to UR7e at {args.robot_ip}:{args.robot_port} ...",
                flush=True,
            )
            send_urscript(args.robot_ip, args.robot_port, Path(args.script))
            print("URScript sent. Waiting for UR7e to connect back...", flush=True)
        except OSError as exc:
            self.error = (
                f"Failed to send URScript to {args.robot_ip}:{args.robot_port}: "
                f"{exc.__class__.__name__}: {exc}"
            )
            print(self.error, flush=True)
            self.stop_event.set()


class DryRunSensorWorker:
    def __init__(self, realtime_buffer, stop_event, duration_s=3.0, sample_rate_hz=100.0):
        self.buffer = realtime_buffer
        self.stop_event = stop_event
        self.duration_s = float(duration_s)
        self.sample_period_s = 1.0 / float(sample_rate_hz)
        self.thread = threading.Thread(target=self.run, name="dry-run-sensor-worker", daemon=True)

    def start(self):
        self.thread.start()

    def join(self, timeout=None):
        self.thread.join(timeout=timeout)

    def stop(self):
        self.stop_event.set()

    def run(self):
        start = time.monotonic()
        tick = 0
        while not self.stop_event.is_set():
            now = time.monotonic()
            elapsed = now - start
            if elapsed >= self.duration_s:
                self.stop_event.set()
                break
            tcp = np.array([
                0.35 + 0.01 * np.sin(0.7 * elapsed),
                -0.10 + 0.01 * np.cos(0.5 * elapsed),
                0.28 + 0.004 * np.sin(0.9 * elapsed),
            ], dtype=np.float32)
            force = np.array([
                3.0 * np.sin(1.3 * elapsed),
                2.0 * np.cos(1.1 * elapsed),
                1.0 * np.sin(0.8 * elapsed),
            ], dtype=np.float32)
            self.buffer.append(now, tcp, force, elapsed_time=elapsed)
            tick += 1
            next_time = start + tick * self.sample_period_s
            time.sleep(max(0.0, next_time - time.monotonic()))


class HostAdmittanceIntegrator:
    """Host-side copy of the current URScript admittance position generator."""

    def __init__(self, cfg, dt_s):
        admittance_cfg = cfg.get("admittance", {})
        scale_mass = float(admittance_cfg.get("scale_mass", 1.5))
        scale_damping = float(admittance_cfg.get("scale_damping", 1.5))
        self.mass = np.asarray(admittance_cfg.get("mass", [8.0, 8.0, 8.0]), dtype=np.float32) / scale_mass
        self.damping = np.asarray(admittance_cfg.get("damping", [140.0, 140.0, 140.0]), dtype=np.float32) / scale_damping
        self.dt_s = float(dt_s)
        self.velocity = np.zeros(3, dtype=np.float32)
        self.target_abs = None

    def reset(self, tcp_position):
        self.velocity[:] = 0.0
        self.target_abs = np.asarray(tcp_position, dtype=np.float32).copy()

    def reanchor(self, tcp_position):
        self.target_abs = np.asarray(tcp_position, dtype=np.float32).copy()

    def update(self, force, fallback_tcp, dt_s=None):
        if self.target_abs is None:
            self.reset(fallback_tcp)
        dt_s = self.dt_s if dt_s is None else max(float(dt_s), 1.0e-4)
        force = np.asarray(force, dtype=np.float32)
        accel = (force - self.damping * self.velocity) / self.mass
        next_velocity = self.velocity + accel * dt_s
        self.target_abs = self.target_abs + next_velocity * dt_s
        self.velocity = next_velocity.astype(np.float32)
        return self.target_abs.copy()


def check_policy_tracking_script_safety(script_path):
    script_path = resolve(script_path)
    text = script_path.read_text(encoding="utf-8")
    checks = {
        "max_command_linear_speed": "max_command_linear_speed = 1.0",
        "max_command_displacement": "max_command_displacement = 0.8",
        "tcp_speed_limit": "tcp_speed_limit = 1.0",
        "stop_acceleration": "stop_acceleration = 0.25",
        "sample_frequency": "sample_frequency = 400.0",
    }
    missing = [name for name, needle in checks.items() if needle not in text]
    if missing:
        raise ValueError(
            "Selected Stage 2 URScript does not match expected position-tracking "
            f"safety profile: {', '.join(missing)}."
        )
    return script_path


def send_position_command(conn, command_delta):
    command_delta = np.asarray(command_delta, dtype=np.float32).reshape(3)
    if not np.all(np.isfinite(command_delta)):
        raise RuntimeError("COMMAND_NONFINITE")
    conn.sendall(
        f"({command_delta[0]:.9f},{command_delta[1]:.9f},{command_delta[2]:.9f})\n".encode("ascii")
    )


class RobotSharedControlWorker:
    """400 Hz socket bridge for Stage 2 shared position control."""

    def __init__(self, cfg, realtime_buffer, stop_event, controller):
        self.cfg = cfg
        self.buffer = realtime_buffer
        self.stop_event = stop_event
        self.controller = controller
        self.conn = None
        self.recv_buffer = b""
        self.initial_joint_angles = None
        self.initial_tcp_pose = None
        self.last_status = None
        self.stopped = False
        self.error = None
        self.return_status_seen = False
        self.thread = threading.Thread(target=self.run, name="robot-shared-control-worker", daemon=True)

    def start(self):
        self.thread.start()

    def join(self, timeout=None):
        self.thread.join(timeout=timeout)

    def stop(self):
        self.stop_event.set()
        if self.conn is not None:
            send_stop_command(self.conn, self.cfg["robot"].get("return_to_initial", True))

    def run(self):
        robot_cfg = self.cfg["robot"]
        script_path = check_policy_tracking_script_safety(robot_cfg["script"])
        print(
            "Safety profile: Stage 2 host position tracking, "
            "command/TCP speed limits set to 1.0 m/s.",
            flush=True,
        )
        args = argparse.Namespace(
            robot_ip=robot_cfg["robot_ip"],
            robot_port=int(robot_cfg["robot_port"]),
            script=str(script_path),
            send_delay=float(robot_cfg.get("send_delay_s", 0.5)),
        )
        sender = threading.Thread(target=self._delayed_send, args=(args,), daemon=True)
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listen_host = robot_cfg.get("listen_host", "0.0.0.0")
            listen_port = int(robot_cfg["listen_port"])
            server.bind((listen_host, listen_port))
            server.listen(1)
            server.settimeout(float(robot_cfg.get("connect_timeout_s", 30.0)))
            sender.start()
            conn, peer = server.accept()
            self.conn = conn
            print(f"UR7e connected from {peer[0]}:{peer[1]}", flush=True)
            conn.settimeout(0.2)
            start_time = time.monotonic()
            last_tick_time = start_time
            observer_period_s = 1.0 / float(self.cfg["runtime"].get("sample_rate_hz", 100.0))
            next_observer_elapsed = 0.0
            while not self.stop_event.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                self.recv_buffer += chunk
                while b"\n" in self.recv_buffer:
                    raw_line, self.recv_buffer = self.recv_buffer.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    message_type, payload = parse_robot_line(line)
                    if message_type == "error":
                        self.error = format_robot_error(payload)
                        print(f"UR7e ERROR: {self.error}", flush=True)
                        self.stop_event.set()
                        break
                    if message_type == "status":
                        self.last_status = ",".join(payload)
                        print(f"UR7e STATUS: {self.last_status}", flush=True)
                        expected_status = (
                            "RETURNED_TO_INITIAL"
                            if robot_cfg.get("return_to_initial", True)
                            else "STOPPED_WITHOUT_RETURN"
                        )
                        if payload and payload[0] == expected_status:
                            self.stopped = True
                            self.return_status_seen = True
                            self.stop_event.set()
                            break
                        continue
                    if message_type == "init":
                        joint_angles, tcp_pose, _calibrated_wrench, _wrench_offset = payload
                        self.initial_joint_angles = joint_angles
                        self.initial_tcp_pose = tcp_pose
                        self.controller.reset(np.asarray(tcp_pose[:3], dtype=np.float32))
                        print(
                            "UR7e initial TCP: "
                            f"x={tcp_pose[0]:.6f}, y={tcp_pose[1]:.6f}, z={tcp_pose[2]:.6f}",
                            flush=True,
                        )
                        continue
                    if message_type != "data" or self.initial_tcp_pose is None:
                        continue
                    _joint_angles, tcp_pose, _calibrated_wrench, _wrench_offset, control_force = payload
                    now = time.monotonic()
                    elapsed_time = now - start_time
                    tcp_xyz = np.asarray(tcp_pose[:3], dtype=np.float32)
                    if elapsed_time + 1.0e-9 >= next_observer_elapsed:
                        self.buffer.append(now, tcp_position=tcp_xyz, force=control_force, elapsed_time=elapsed_time)
                        while next_observer_elapsed <= elapsed_time:
                            next_observer_elapsed += observer_period_s
                    dt_s = max(1.0e-4, now - last_tick_time)
                    last_tick_time = now
                    command_abs = self.controller.update(tcp_xyz, np.asarray(control_force, dtype=np.float32), dt_s)
                    command_delta = command_abs - np.asarray(self.initial_tcp_pose[:3], dtype=np.float32)
                    send_position_command(conn, command_delta)
        except Exception as exc:
            self.error = f"{exc.__class__.__name__}: {exc}"
            print(f"Stage 2 robot worker safety stop: {self.error}", flush=True)
            print(f"Stage 2 command diagnostics: {self.controller.format_command_diagnostics()}", flush=True)
            if self.conn is not None:
                send_stop_command(self.conn, robot_cfg.get("return_to_initial", True))
        finally:
            if self.conn is not None:
                if self.return_status_seen:
                    print("UR7e return already confirmed; closing worker.", flush=True)
                    close_collection_connection(self.conn)
                else:
                    print("Requesting UR7e stop and return-to-initial sequence...", flush=True)
                    send_stop_command(self.conn, robot_cfg.get("return_to_initial", True))
                    self.recv_buffer, stopped = wait_for_robot_stop(
                        self.conn,
                        self.recv_buffer,
                        robot_cfg.get("return_to_initial", True),
                        timeout_s=float(robot_cfg.get("return_timeout_s", 20.0)),
                    )
                    self.stopped = stopped
                    if stopped:
                        print("UR7e stop/return confirmed.", flush=True)
                    else:
                        print("Timed out waiting for UR7e stop/return confirmation.", flush=True)
                    close_collection_connection(self.conn)
            self.stop_event.set()
            server.close()

    def _delayed_send(self, args):
        time.sleep(args.send_delay)
        try:
            print(f"Sending {args.script} to UR7e at {args.robot_ip}:{args.robot_port} ...", flush=True)
            send_urscript(args.robot_ip, args.robot_port, Path(args.script))
            print("URScript sent. Waiting for UR7e to connect back...", flush=True)
        except OSError as exc:
            self.error = f"Failed to send URScript: {exc.__class__.__name__}: {exc}"
            print(self.error, flush=True)
            self.stop_event.set()


class Stage2Controller:
    def __init__(self, cfg, realtime_buffer):
        self.cfg = cfg
        self.buffer = realtime_buffer
        robot_cfg = cfg.get("robot", {})
        control_cfg = cfg.get("control", {})
        self.command_sample_period_s = 1.0 / float(control_cfg.get("command_rate_hz", 400.0))
        self.max_linear_speed = float(control_cfg.get("max_command_linear_speed_m_s", 0.8))
        self.max_displacement = float(control_cfg.get("max_command_displacement_m", 0.8))
        self.admittance = HostAdmittanceIntegrator(cfg, self.command_sample_period_s)
        self.authority = AuthorityArbitrator(cfg.get("authority", {}))
        self.policy = Module3Policy(cfg.get("module3", {}), WORKSPACE_ROOT)
        self.module3_worker = AsyncModule3Worker(self.policy)
        self.control_ticks_per_policy_step = max(
            1,
            int(round(self.policy.sample_period_s / self.command_sample_period_s)),
        )
        self.active_plan = ActivePlan(
            sample_period_s=self.policy.sample_period_s,
            overlap_ms=cfg.get("module3", {}).get("plan_overlap_ms", 30.0),
            max_linear_speed=self.max_linear_speed,
            max_displacement=self.max_displacement,
        )
        self.state_machine = RuntimeStateMachine(
            cfg["runtime"]["history_steps"],
            fresh_window_steps=fresh_human_window_steps(cfg),
        )
        self.pipeline = InferencePipeline(cfg, dry_run=False)
        self.candidate_goals, _ = configured_candidate_goals(cfg, dry_run=False)
        self.goal_ids = [goal["id"] for goal in self.candidate_goals]
        self.goal_positions = [np.asarray(goal["position"], dtype=np.float32) for goal in self.candidate_goals]
        self.release_detector = HumanReleaseDetector(cfg.get("human_release", {}))
        self.locked_goal_id = None
        self.locked_goal_position = None
        self.locked_belief = None
        self.lock_timestamp = None
        self.active_goal_id = None
        self.active_goal_position = None
        self.goal_commit_reason = None
        self.committed_belief = None
        self.commit_timestamp = None
        self.belief_frozen = False
        self.valid_belief_update_seen = False
        self.goal_generation_id = 0
        self.full_override_triggered = False
        self.next_module12_tick = 0.0
        self.next_module3_tick = 0.0
        self.next_authority_tick = 0.0
        self.next_plan_id = 0
        self.previous_command_abs = None
        self.previous_tcp = None
        self.last_authority = None
        self.full_disagreement_count = 0
        self.last_output = None
        self.last_module3 = None
        self.pending_module3_result = None
        self.last_command_diagnostics = None
        self.control_tick = 0

    def reset(self, initial_tcp):
        self.admittance.reset(initial_tcp)
        self.previous_command_abs = np.asarray(initial_tcp, dtype=np.float32).copy()
        self.previous_tcp = np.asarray(initial_tcp, dtype=np.float32).copy()
        self.control_tick = 0
        self.last_command_diagnostics = self._command_diagnostics(
            np.zeros(3, dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            0.0,
            "reset",
        )

    def update(self, tcp_position, force, dt_s):
        tcp_position = np.asarray(tcp_position, dtype=np.float32)
        force = np.asarray(force, dtype=np.float32)
        snapshot = self.buffer.snapshot()
        previous_state = self.state_machine.state
        self.state_machine.update(snapshot.sample_count if snapshot else 0)
        if previous_state == RuntimeState.FRESH_HUMAN_WINDOW and self.state_machine.state == RuntimeState.HUMAN_GUIDED:
            self.release_detector.reset(keep_activity=True)
            self.valid_belief_update_seen = False
        self.release_detector.update(
            force,
            dt_s,
            allow_activity=self.state_machine.state in {RuntimeState.HUMAN_GUIDED, RuntimeState.FRESH_HUMAN_WINDOW},
            allow_release=self.state_machine.state == RuntimeState.HUMAN_GUIDED,
        )
        if self.previous_command_abs is None:
            self.previous_command_abs = tcp_position.copy()
        command_prev = self.previous_command_abs.copy()
        policy_dt_s = self._bounded_policy_dt(dt_s)
        self.admittance.reanchor(command_prev)
        admittance_abs = self.admittance.update(force, tcp_position, dt_s=policy_dt_s)
        delta_h = admittance_abs - command_prev
        delta_r = np.zeros(3, dtype=np.float32)
        delta_cmd = delta_h.copy()
        command_mode = "human_admittance"
        now = time.monotonic()
        if (
            snapshot is not None
            and self.state_machine.state == RuntimeState.HUMAN_GUIDED
            and now >= self.next_module12_tick
        ):
            self._update_goal_pipeline(snapshot)
            self.next_module12_tick = now + 1.0 / float(self.cfg["runtime"].get("inference_rate_hz", 20.0))
        self._update_module3(now, tcp_position, command_prev)
        self._update_authority(now)

        if self.state_machine.state in {
            RuntimeState.WARMUP,
            RuntimeState.HUMAN_GUIDED,
            RuntimeState.GOAL_COMMITTED_PENDING_M3,
            RuntimeState.FRESH_HUMAN_WINDOW,
        }:
            command_abs = admittance_abs
        else:
            alpha_h = self.last_authority.alpha_h if self.last_authority is not None else 1.0
            if alpha_h > 1.0e-6:
                self.active_plan.reanchor(command_prev)
            delta_r = self._robot_delta_at_control_dt(command_prev, policy_dt_s)
            delta_cmd = alpha_h * delta_h + (1.0 - alpha_h) * delta_r
            command_mode = "shared_blend"
            speed = float(np.linalg.norm(delta_cmd) / policy_dt_s)
            wire_speed = float(np.linalg.norm(delta_cmd) / self.command_sample_period_s)
            if speed > self.max_linear_speed:
                self.last_command_diagnostics = self._command_diagnostics(
                    delta_h,
                    delta_r,
                    delta_cmd,
                    policy_dt_s,
                    command_mode,
                    actual_host_dt_s=dt_s,
                )
                raise RuntimeError(
                    "SHARED_CONTROL_SPEED_LIMIT,"
                    f"{speed:.9f},LIMIT,{self.max_linear_speed:.9f},"
                    f"HUMAN_POLICY_SPEED,{self.last_command_diagnostics['human_policy_speed_m_s']:.9f},"
                    f"ROBOT_POLICY_SPEED,{self.last_command_diagnostics['robot_policy_speed_m_s']:.9f},"
                    f"BLENDED_COMMAND_SPEED,{self.last_command_diagnostics['blended_command_speed_m_s']:.9f}"
                )
            if wire_speed > self.max_linear_speed:
                self.last_command_diagnostics = self._command_diagnostics(
                    delta_h,
                    delta_r,
                    delta_cmd,
                    policy_dt_s,
                    command_mode,
                    actual_host_dt_s=dt_s,
                )
                raise RuntimeError(
                    "SHARED_CONTROL_WIRE_SPEED_LIMIT,"
                    f"{wire_speed:.9f},LIMIT,{self.max_linear_speed:.9f},"
                    f"POLICY_DT,{policy_dt_s:.9f},NOMINAL_WIRE_DT,{self.command_sample_period_s:.9f}"
                )
            command_abs = command_prev + delta_cmd
        self.last_command_diagnostics = self._command_diagnostics(
            delta_h,
            delta_r,
            delta_cmd,
            policy_dt_s,
            command_mode,
            actual_host_dt_s=dt_s,
        )
        if float(np.linalg.norm(command_abs - tcp_position)) > self.max_displacement:
            raise RuntimeError(
                "SHARED_CONTROL_DISPLACEMENT_LIMIT,"
                f"HUMAN_POLICY_SPEED,{self.last_command_diagnostics['human_policy_speed_m_s']:.9f},"
                f"ROBOT_POLICY_SPEED,{self.last_command_diagnostics['robot_policy_speed_m_s']:.9f},"
                f"BLENDED_COMMAND_SPEED,{self.last_command_diagnostics['blended_command_speed_m_s']:.9f}"
            )
        self.previous_command_abs = command_abs.astype(np.float32)
        self.previous_tcp = tcp_position.copy()
        self.control_tick += 1
        return self.previous_command_abs

    def _command_diagnostics(self, delta_h, delta_r, delta_cmd, dt_s, command_mode, actual_host_dt_s=None):
        dt_s = max(float(dt_s), 1.0e-4)
        delta_h = np.asarray(delta_h, dtype=np.float32).reshape(3)
        delta_r = np.asarray(delta_r, dtype=np.float32).reshape(3)
        delta_cmd = np.asarray(delta_cmd, dtype=np.float32).reshape(3)
        human_norm = float(np.linalg.norm(delta_h))
        robot_norm = float(np.linalg.norm(delta_r))
        command_norm = float(np.linalg.norm(delta_cmd))
        diagnostics = {
            "human_policy_speed_m_s": human_norm / dt_s,
            "robot_policy_speed_m_s": robot_norm / dt_s,
            "blended_command_speed_m_s": command_norm / dt_s,
            "human_policy_delta_norm_m": human_norm,
            "robot_policy_delta_norm_m": robot_norm,
            "blended_command_delta_norm_m": command_norm,
            "command_dt_s": dt_s,
            "actual_host_dt_s": None if actual_host_dt_s is None else float(actual_host_dt_s),
            "command_mode": command_mode,
        }
        interpolation = getattr(self.active_plan, "last_interpolation_diagnostics", None)
        if interpolation:
            diagnostics.update(interpolation)
        return diagnostics

    def _bounded_policy_dt(self, actual_host_dt_s):
        actual_host_dt_s = max(float(actual_host_dt_s), 1.0e-4)
        return min(
            max(actual_host_dt_s, self.command_sample_period_s),
            self.policy.sample_period_s,
        )

    def format_command_diagnostics(self):
        diag = self.last_command_diagnostics or {}
        if not diag:
            command_text = "command diagnostics unavailable"
        else:
            command_text = (
                "human_policy_speed="
                f"{diag.get('human_policy_speed_m_s', 0.0):.6f} m/s, "
                "robot_policy_speed="
                f"{diag.get('robot_policy_speed_m_s', 0.0):.6f} m/s, "
                "blended_command_speed="
                f"{diag.get('blended_command_speed_m_s', 0.0):.6f} m/s, "
                "mode="
                f"{diag.get('command_mode', '')}"
            )
        plan_diag = getattr(self.active_plan, "last_speed_diagnostics", None)
        if not plan_diag:
            return command_text
        return (
            f"{command_text}; latest_module3_speed_fault="
            f"{plan_diag.get('source')}, "
            f"robot_policy_speed={plan_diag.get('robot_policy_speed_m_s', 0.0):.6f} m/s, "
            f"limit={plan_diag.get('limit_m_s', 0.0):.6f} m/s"
        )

    def _update_goal_pipeline(self, snapshot):
        if self.state_machine.state != RuntimeState.HUMAN_GUIDED:
            return
        if self.active_goal_id is not None or self.belief_frozen:
            return
        output = None
        if (
            not self.cfg["runtime"].get("run_inference_only_on_active_force", False)
            or force_is_active(snapshot.force, self.cfg.get("belief_tracker", {}).get("active_force_epsilon", 1.0e-9))
        ):
            output = self.pipeline.update(snapshot, self.candidate_goals)
            output["state"] = self.state_machine.state.value
            if output.get("belief") is not None:
                self.valid_belief_update_seen = output.get("module2") is not None or self.valid_belief_update_seen
                self.last_output = self._decorate_output(output)
        belief = (output or self.last_output or {}).get("belief") or {}
        locked_goal = belief.get("locked_goal")
        if locked_goal:
            goal_index = self.goal_ids.index(locked_goal)
            self._commit_goal(goal_index, "belief_lock", snapshot.timestamp, locked=True)
            return
        if self._valid_release_commit_ready(belief):
            goal_index = unique_top_belief(
                belief.get("belief", []),
                self.goal_ids,
                tie_epsilon=float(self.cfg.get("human_release", {}).get("tie_epsilon", 1.0e-6)),
            )
            if goal_index is not None:
                self._commit_goal(goal_index, "human_release", snapshot.timestamp, locked=False)

    def _valid_release_commit_ready(self, belief):
        release_cfg = self.cfg.get("human_release", {})
        if not release_cfg.get("enabled", True):
            return False
        if release_cfg.get("require_valid_belief_update", True) and not self.valid_belief_update_seen:
            return False
        release_state = self.release_detector.last_state
        if not release_state.human_release_detected:
            return False
        values = np.asarray(belief.get("belief", []), dtype=np.float64)
        if values.size == 0 or float(np.max(values)) > float(self.cfg.get("belief_tracker", {}).get("confidence_threshold", 0.90)):
            return False
        return True

    def _commit_goal(self, goal_index, reason, timestamp, locked):
        self.goal_generation_id += 1
        self.active_goal_id = self.goal_ids[goal_index]
        self.active_goal_position = self.goal_positions[goal_index].copy()
        self.goal_commit_reason = reason
        self.commit_timestamp = float(timestamp)
        self.full_override_triggered = False
        belief_values = np.asarray((self.last_output or {}).get("belief", {}).get("belief", []), dtype=np.float32)
        self.committed_belief = belief_values.copy() if belief_values.size else None
        self.belief_frozen = True
        if locked:
            self.locked_goal_id = self.active_goal_id
            self.locked_goal_position = self.active_goal_position.copy()
            self.locked_belief = (
                float(self.committed_belief[goal_index])
                if self.committed_belief is not None and goal_index < len(self.committed_belief)
                else None
            )
            self.lock_timestamp = float(timestamp)
        else:
            self.locked_goal_id = None
            self.locked_goal_position = None
            self.locked_belief = None
            self.lock_timestamp = None
        if self.last_output is not None:
            self.last_output = self._decorate_output(self.last_output)
        self.state_machine.goal_committed()
        print(
            "Goal committed: "
            f"id={self.active_goal_id}, reason={reason}, "
            f"generation={self.goal_generation_id}. Waiting for Module 3 plan...",
            flush=True,
        )

    def _decorate_output(self, output):
        output = dict(output)
        release = self.release_detector.last_state
        output["goal_commit"] = {
            "human_activity_seen": release.human_activity_seen,
            "release_candidate": release.release_candidate,
            "release_hold_ms": release.release_hold_ms,
            "human_release_detected": release.human_release_detected,
            "belief_frozen": self.belief_frozen,
            "active_goal_id": self.active_goal_id,
            "active_goal_position": self.active_goal_position.tolist() if self.active_goal_position is not None else None,
            "locked_goal_id": self.locked_goal_id,
            "goal_commit_reason": self.goal_commit_reason or "none",
            "committed_belief": self.committed_belief.tolist() if self.committed_belief is not None else None,
            "goal_generation_id": self.goal_generation_id,
            "override_counter": self.full_disagreement_count,
            "full_override_triggered": self.full_override_triggered,
            "valid_belief_update_seen": self.valid_belief_update_seen,
        }
        return output

    def _policy_boundary_ready(self):
        control_tick = int(getattr(self, "control_tick", 0))
        ticks_per_step = int(getattr(self, "control_ticks_per_policy_step", 1))
        return control_tick % max(1, ticks_per_step) == 0

    def _update_module3(self, now, tcp_position, expected_anchor_abs=None):
        if expected_anchor_abs is None:
            expected_anchor_abs = np.asarray(tcp_position, dtype=np.float32)
        result = self.module3_worker.pop()
        if result is not None:
            self.pending_module3_result = result
        pending_result = getattr(self, "pending_module3_result", None)
        if pending_result is not None and self._policy_boundary_ready():
            result = pending_result
            self.pending_module3_result = None
            if result.generation_id != self.goal_generation_id:
                print(
                    "Discarded stale Module 3 result: "
                    f"plan_id={result.plan_id}, result_generation={result.generation_id}, "
                    f"current_generation={self.goal_generation_id}",
                    flush=True,
                )
                return
            age_steps = self.active_plan.load(result, now, expected_anchor_abs)
            self.last_module3 = {
                "plan_id": result.plan_id,
                "inference_start_timestamp": result.inference_start_timestamp,
                "inference_end_timestamp": result.inference_end_timestamp,
                "inference_latency_ms": result.inference_latency_ms,
                "plan_age_steps": age_steps,
                "plan_age_ms": self.active_plan.last_age_ms,
                "plan_remaining_steps": self.active_plan.remaining_steps(),
            }
            self.state_machine.module3_ready()
            print(
                "Module 3 plan loaded: "
                f"plan_id={result.plan_id}, generation={result.generation_id}, "
                f"latency_ms={result.inference_latency_ms:.3f}, age_steps={age_steps}, "
                f"remaining_steps={self.active_plan.remaining_steps()}",
                flush=True,
            )
        if getattr(self, "pending_module3_result", None) is not None:
            return
        if self.active_goal_id is None or self.active_goal_position is None or now < self.next_module3_tick:
            return
        if not self.module3_worker.can_launch():
            return
        refresh_remaining_steps = int(
            self.cfg.get("module3", {}).get("plan_refresh_remaining_steps", 20)
        )
        if (
            self.state_machine.state == RuntimeState.SHARED_CONTROL
            and self.active_plan.has_plan()
            and self.active_plan.remaining_steps() > refresh_remaining_steps
        ):
            self.next_module3_tick = now + 1.0 / float(self.cfg.get("module3", {}).get("frequency_hz", 20.0))
            return
        snapshot = self.buffer.snapshot()
        tcp_hist = self.buffer.tcp_history(self.policy.hist_len + 1)
        if len(tcp_hist) < self.policy.hist_len + 1:
            return
        task = Module3Task(
            plan_id=self.next_plan_id,
            generation_id=self.goal_generation_id,
            snapshot_timestamp=snapshot.timestamp if snapshot is not None else now,
            snapshot_tcp=snapshot.tcp_position.copy() if snapshot is not None else tcp_position.copy(),
            tcp_history=tcp_hist,
            locked_goal_position=self.active_goal_position.copy(),
        )
        if self.module3_worker.launch(task):
            print(
                "Module 3 plan launched: "
                f"plan_id={task.plan_id}, generation={task.generation_id}, "
                f"state={self.state_machine.state.value}, "
                f"remaining_steps={self.active_plan.remaining_steps()}",
                flush=True,
            )
            self.next_plan_id += 1
            self.next_module3_tick = now + 1.0 / float(self.cfg.get("module3", {}).get("frequency_hz", 20.0))

    def _update_authority(self, now):
        if self.state_machine.state != RuntimeState.SHARED_CONTROL or now < self.next_authority_tick:
            return
        horizon_steps = max(
            1,
            int(round(self.authority.robot_direction_horizon_ms / 1000.0 / self.policy.sample_period_s)),
        )
        force_window = self.buffer.recent_force_window(1.0 / self.authority.frequency_hz)
        robot_future_delta = self.active_plan.future_deltas(horizon_steps)
        self.last_authority = self.authority.update(force_window, robot_future_delta)
        if self.last_authority.full_disagreement:
            self.full_disagreement_count += 1
        else:
            self.full_disagreement_count = 0
        if (
            self.cfg.get("override", {}).get("enabled", True)
            and self.full_disagreement_count >= int(self.cfg.get("override", {}).get("full_disagreement_consecutive_updates", 3))
        ):
            self.full_override_triggered = True
            self._intent_reset()
        if self.last_output is not None:
            self.last_output = self._decorate_output(self.last_output)
        self.next_authority_tick = now + 1.0 / self.authority.frequency_hz

    def _intent_reset(self):
        self.goal_generation_id += 1
        self.active_plan.clear()
        self.module3_worker.cancel()
        self.pending_module3_result = None
        self.active_goal_id = None
        self.active_goal_position = None
        self.goal_commit_reason = None
        self.committed_belief = None
        self.commit_timestamp = None
        self.belief_frozen = False
        self.valid_belief_update_seen = False
        self.locked_goal_id = None
        self.locked_goal_position = None
        self.locked_belief = None
        self.lock_timestamp = None
        self.pipeline.reset_belief(self.candidate_goals)
        snapshot = self.buffer.snapshot()
        self.state_machine.override(snapshot.sample_count if snapshot else 0)
        self.full_disagreement_count = 0
        self.release_detector.reset(keep_activity=False)
        self.last_output = self._decorate_output({
            "state": self.state_machine.state.value,
            "module1": None,
            "module2": None,
            "belief": self.pipeline._belief_output(self.candidate_goals, snapshot),
            "timing": {},
            "module3": None,
        })

    def _robot_delta_at_control_dt(self, previous_command_abs, dt_s=None):
        if not self.active_plan.has_plan():
            return np.zeros(3, dtype=np.float32)
        if dt_s is None:
            dt_s = self.command_sample_period_s
        return self.active_plan.step_delta(previous_command_abs, dt_s=dt_s)

    def stop(self):
        self.module3_worker.stop()


def finalize_session(logger, metadata):
    summary = None
    plot_path = None
    print("Finalizing session: closing CSV log...", flush=True)
    logger.close()
    try:
        print("Finalizing session: saving metadata...", flush=True)
        logger.save_metadata(metadata)
    except Exception as exc:
        print(f"Metadata save failed: {exc}", flush=True)
    try:
        print("Finalizing session: saving timing summary...", flush=True)
        summary = logger.save_timing_summary()
    except Exception as exc:
        print(f"Timing summary save failed: {exc}", flush=True)
        summary = {
            "inference_count": len(getattr(logger, "rows", [])),
            "deadline_miss_count": None,
            "module1_latency_ms": {"mean": None, "p95": None, "max": None},
            "module2_latency_ms": {"mean": None, "p95": None, "max": None},
            "total_latency_ms": {"mean": None, "p95": None, "max": None},
            "final_instant_probabilities": {goal_id: None for goal_id in getattr(logger, "goal_ids", [])},
            "final_belief": {goal_id: None for goal_id in getattr(logger, "goal_ids", [])},
            "locked_goal": None,
        }
    try:
        if logger.csv_path.exists():
            print("Finalizing session: drawing intent/diagnostic plot...", flush=True)
            plot_path = plot_session(logger.session_dir)
        else:
            print(f"Plot skipped: missing inference log at {logger.csv_path}", flush=True)
    except Exception as exc:
        print(f"Plot failed: {exc}", flush=True)
    return summary, plot_path


def inference_loop(cfg, config_path, dry_run):
    if cfg.get("module3", {}).get("enabled", False) and not dry_run:
        return stage2_online_loop(cfg, config_path)

    candidate_goals, synthetic_goals = configured_candidate_goals(cfg, dry_run=dry_run)
    runtime_cfg = cfg["runtime"]
    realtime_buffer = RealtimeBuffer(
        history_steps=runtime_cfg["history_steps"],
        sample_rate_hz=runtime_cfg.get("sample_rate_hz", 100.0),
    )
    state_machine = RuntimeStateMachine(
        runtime_cfg["history_steps"],
        fresh_window_steps=fresh_human_window_steps(cfg),
    )
    stop_event = threading.Event()
    pipeline = InferencePipeline(cfg, dry_run=dry_run)
    logger = SessionLogger(
        resolve(cfg["paths"]["outputs"]),
        cfg,
        resolve(config_path),
        candidate_goals,
    )
    logger.open()

    worker = (
        DryRunSensorWorker(
            realtime_buffer,
            stop_event,
            duration_s=cfg.get("dry_run", {}).get("duration_s", 3.0),
            sample_rate_hz=runtime_cfg.get("sample_rate_hz", 100.0),
        )
        if dry_run
        else RobotAdmittanceWorker(cfg, realtime_buffer, stop_event)
    )
    worker.start()

    inference_count = 0
    start_monotonic = time.monotonic()
    next_tick = start_monotonic
    last_output = None
    waiting_for_active_force_reported = False
    active_force_epsilon = float(
        cfg.get("belief_tracker", {}).get("active_force_epsilon", 1e-9)
    )
    run_only_on_active_force = bool(
        runtime_cfg.get("run_inference_only_on_active_force", False)
    )
    summary = None
    plot_path = None
    try:
        while not stop_event.is_set():
            now = time.monotonic()
            if now < next_tick:
                time.sleep(min(0.005, next_tick - now))
                continue
            scheduled_time = next_tick
            actual_start = time.monotonic()
            snapshot = realtime_buffer.snapshot()
            if snapshot is not None:
                state_machine.update(snapshot.sample_count)
                if (
                    run_only_on_active_force
                    and snapshot.sample_count >= runtime_cfg["history_steps"]
                    and not force_is_active(snapshot.force, active_force_epsilon)
                ):
                    if not waiting_for_active_force_reported:
                        print(
                            "Waiting to run Module1/Module2 until deadbanded control force is nonzero...",
                            flush=True,
                        )
                        waiting_for_active_force_reported = True
                    next_tick = scheduled_time + (1.0 / float(runtime_cfg["inference_rate_hz"]))
                    while next_tick <= time.monotonic() - (1.0 / float(runtime_cfg["inference_rate_hz"])):
                        next_tick += 1.0 / float(runtime_cfg["inference_rate_hz"])
                    continue
                if force_is_active(snapshot.force, active_force_epsilon):
                    waiting_for_active_force_reported = False
                output = pipeline.update(snapshot, candidate_goals)
                output["state"] = state_machine.state.value
                actual_end = time.monotonic()
                if output.get("module2") is not None:
                    logger.log(snapshot, output, scheduled_time, actual_start, actual_end)
                    inference_count += 1
                    last_output = output
            next_tick = scheduled_time + (1.0 / float(runtime_cfg["inference_rate_hz"]))
            while next_tick <= time.monotonic() - (1.0 / float(runtime_cfg["inference_rate_hz"])):
                next_tick += 1.0 / float(runtime_cfg["inference_rate_hz"])
    except KeyboardInterrupt:
        print("\nCtrl+C pressed. Stopping runtime...", flush=True)
        worker.stop()
    finally:
        stop_event.set()
        join_timeout_s = 5.0
        if not dry_run:
            join_timeout_s = float(cfg["robot"].get("return_timeout_s", 20.0)) + 2.0
        worker.join(timeout=join_timeout_s)
        if not dry_run and worker.thread.is_alive():
            print("Robot worker is still waiting for UR7e; closing session after timeout.", flush=True)
        metadata = {
            "dry_run": dry_run,
            "synthetic_goals": synthetic_goals,
            "admittance_safety_profile": EXPECTED_ADMITTANCE_SAFETY,
            "return_to_initial": None if dry_run else cfg["robot"].get("return_to_initial", True),
            "return_delay_s": None if dry_run else 0.0,
            "robot_stop_confirmed": None if dry_run else worker.stopped,
            "robot_error": None if dry_run else worker.error,
            "robot_initial_tcp_pose": None if dry_run else worker.initial_tcp_pose,
            "module1_history_len": pipeline.module1_hist_len,
            "module1_pred_len": pipeline.module1_pred_len,
            "module1_prediction_horizon_s": pipeline.module1_prediction_horizon_s,
            "module1_checkpoint": str(pipeline.module1_checkpoint_path),
            "module2_checkpoint": str(pipeline.module2_checkpoint_path) if pipeline.module2_checkpoint_path else None,
            "module2_untrained": pipeline.untrained_module2,
        }
        summary, plot_path = finalize_session(logger, metadata)
        print_summary(logger.session_dir, summary, last_output, plot_path, time.monotonic() - start_monotonic)

    return logger.session_dir


def stage2_online_loop(cfg, config_path):
    candidate_goals, synthetic_goals = configured_candidate_goals(cfg, dry_run=False)
    runtime_cfg = cfg["runtime"]
    realtime_buffer = RealtimeBuffer(
        history_steps=runtime_cfg["history_steps"],
        sample_rate_hz=runtime_cfg.get("sample_rate_hz", 100.0),
    )
    stop_event = threading.Event()
    controller = Stage2Controller(cfg, realtime_buffer)
    logger = SessionLogger(
        resolve(cfg["paths"]["outputs"]),
        cfg,
        resolve(config_path),
        candidate_goals,
    )
    logger.open()
    worker = RobotSharedControlWorker(cfg, realtime_buffer, stop_event, controller)
    worker.start()
    start_monotonic = time.monotonic()
    last_logged_count = 0
    summary = None
    plot_path = None
    try:
        while not stop_event.is_set():
            snapshot = realtime_buffer.snapshot()
            if snapshot is not None and snapshot.sample_count != last_logged_count:
                output = controller.last_output or {
                    "state": controller.state_machine.state.value,
                    "module1": None,
                    "module2": None,
                    "belief": None,
                    "timing": {},
                    "module3": None,
                }
                output = dict(output)
                output["state"] = controller.state_machine.state.value
                if controller.last_module3 is not None:
                    controller.last_module3["plan_remaining_steps"] = controller.active_plan.remaining_steps()
                    output["module3"] = controller.last_module3
                    output.setdefault("timing", {})["module3_latency_ms"] = controller.last_module3["inference_latency_ms"]
                if controller.last_authority is not None:
                    auth = controller.last_authority
                    output["authority"] = {
                        "alpha_h": auth.alpha_h,
                        "alpha_r": auth.alpha_r,
                        "disagreement_N": auth.disagreement_N,
                        "force_parallel_N": auth.force_parallel_N,
                        "force_pos_N": auth.force_pos_N,
                        "force_opp_N": auth.force_opp_N,
                        "force_perp_N": auth.force_perp_N,
                        "robot_motion_norm_m": auth.robot_motion_norm_m,
                        "full_disagreement": auth.full_disagreement,
                    }
                if controller.last_command_diagnostics is not None:
                    output["command"] = controller.last_command_diagnostics
                now = time.monotonic()
                logger.log(snapshot, output, now, now, now)
                last_logged_count = snapshot.sample_count
            time.sleep(0.002)
    except KeyboardInterrupt:
        print("\nCtrl+C pressed. Stopping Stage 2 runtime...", flush=True)
        worker.stop()
    finally:
        stop_event.set()
        worker.join(timeout=float(cfg["robot"].get("return_timeout_s", 20.0)) + 2.0)
        controller.stop()
        metadata = {
            "dry_run": False,
            "synthetic_goals": synthetic_goals,
            "runtime_state_policy": (
                "WARMUP -> HUMAN_GUIDED -> GOAL_COMMITTED_PENDING_M3 -> "
                "SHARED_CONTROL; sustained full disagreement resets intent."
            ),
            "robot_command_policy": (
                "host-side admittance target and Module 3 target are fused as "
                "Cartesian displacement per control tick, then sent as relative TCP target."
            ),
            "module3_checkpoint": str(controller.policy.checkpoint_path),
            "module3_epoch": controller.policy.epoch,
            "module3_pred_len": controller.policy.pred_len,
            "module3_sample_period_s": controller.policy.sample_period_s,
            "control_sample_period_s": controller.command_sample_period_s,
            "control_ticks_per_module3_step": controller.control_ticks_per_policy_step,
            "module3_plan_refresh_remaining_steps": cfg.get("module3", {}).get("plan_refresh_remaining_steps", 20),
            "module3_plan_overlap_ms": cfg.get("module3", {}).get("plan_overlap_ms", 30.0),
            "module3_output_units": "denormalized consecutive delta x, meter/model sample",
            "locked_goal_id": controller.locked_goal_id,
            "locked_goal_position": (
                controller.locked_goal_position.tolist()
                if controller.locked_goal_position is not None
                else None
            ),
            "locked_belief": controller.locked_belief,
            "lock_timestamp": controller.lock_timestamp,
            "active_goal_id": controller.active_goal_id,
            "active_goal_position": (
                controller.active_goal_position.tolist()
                if controller.active_goal_position is not None
                else None
            ),
            "goal_commit_reason": controller.goal_commit_reason,
            "committed_belief": (
                controller.committed_belief.tolist()
                if controller.committed_belief is not None
                else None
            ),
            "commit_timestamp": controller.commit_timestamp,
            "belief_frozen": controller.belief_frozen,
            "goal_generation_id": controller.goal_generation_id,
            "max_command_linear_speed_m_s": controller.max_linear_speed,
            "last_command_diagnostics": controller.last_command_diagnostics,
            "last_module3_speed_diagnostics": controller.active_plan.last_speed_diagnostics,
            "robot_stop_confirmed": worker.stopped,
            "robot_error": worker.error,
            "robot_initial_tcp_pose": worker.initial_tcp_pose,
        }
        summary, plot_path = finalize_session(logger, metadata)
        print_summary(logger.session_dir, summary, controller.last_output, plot_path, time.monotonic() - start_monotonic)
    return logger.session_dir


def print_summary(session_dir, summary, last_output, plot_path, duration_s):
    print(f"Session directory: {session_dir}")
    print(f"Session duration: {duration_s:.3f}s")
    print(f"Inference count: {summary['inference_count']}")
    print(
        "Module1 mean / p95 latency: "
        f"{summary['module1_latency_ms']['mean']} / {summary['module1_latency_ms']['p95']} ms"
    )
    print(
        "Module2 mean / p95 latency: "
        f"{summary['module2_latency_ms']['mean']} / {summary['module2_latency_ms']['p95']} ms"
    )
    print(
        "Total mean / p95 / max latency: "
        f"{summary['total_latency_ms']['mean']} / "
        f"{summary['total_latency_ms']['p95']} / "
        f"{summary['total_latency_ms']['max']} ms"
    )
    print(f"Deadline miss count: {summary['deadline_miss_count']}")
    print(f"Final instant probabilities: {json.dumps(summary['final_instant_probabilities'], ensure_ascii=False)}")
    print(f"Final belief: {json.dumps(summary['final_belief'], ensure_ascii=False)}")
    print(f"Locked goal: {summary['locked_goal']}")
    module2_output = (last_output or {}).get("module2") or {}
    if module2_output.get("untrained"):
        print("UNTRAINED MODEL: Module 2 ran without a checkpoint.")
    if plot_path is not None:
        print(f"Saved plot: {plot_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(RUNTIME_ROOT / "configs" / "online_eval.yaml"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    try:
        validate_online_config(cfg)
        inference_loop(cfg, args.config, args.dry_run)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
