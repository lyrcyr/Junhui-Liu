import csv
import datetime as dt
import json
import shutil
from pathlib import Path

import yaml


class SessionLogger:
    def __init__(self, output_root, cfg, config_path, candidate_goals):
        self.output_root = Path(output_root)
        self.session_id = dt.datetime.now().strftime("session_%Y%m%d_%H%M%S")
        self.session_dir = self.output_root / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=False)
        self.csv_path = self.session_dir / "inference_log.csv"
        self.metadata_path = self.session_dir / "metadata.yaml"
        self.summary_path = self.session_dir / "timing_summary.json"
        self.goal_config_path = self.session_dir / "goal_config.yaml"
        self._file = None
        self._writer = None
        self.goal_ids = [goal["id"] for goal in candidate_goals]
        self.rows = []
        self.start_wall_time = dt.datetime.now().isoformat(timespec="seconds")
        self.metadata = {
            "created_at": self.start_wall_time,
            "config_path": str(config_path),
            "session_id": self.session_id,
            "runtime_state_policy": "WARMUP -> HUMAN_GUIDED; no handover in stage one",
            "robot_command_policy": "robot_command = admittance_command",
            "module3": None,
        }
        shutil.copyfile(config_path, self.session_dir / "online_eval_config.yaml")
        with self.goal_config_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump({"candidate_goals": cfg["candidate_goals"]}, handle, sort_keys=False)

    def _ensure_session_dir(self):
        self.session_dir.mkdir(parents=True, exist_ok=True)

    def open(self):
        self._ensure_session_dir()
        fieldnames = [
            "timestamp",
            "elapsed_time",
            "state",
            "tcp_x",
            "tcp_y",
            "tcp_z",
            "force_x",
            "force_y",
            "force_z",
            "force_norm",
            "module1_latency_ms",
            "module2_latency_ms",
            "belief_latency_ms",
            "total_latency_ms",
            "deadline_miss",
            "scheduled_time_monotonic",
            "actual_start_time_monotonic",
            "actual_end_time_monotonic",
            "module3_latency_ms",
            "module3_plan_id",
            "module3_plan_age_steps",
            "module3_plan_age_ms",
            "module3_plan_remaining_steps",
            "human_policy_speed_m_s",
            "robot_policy_speed_m_s",
            "blended_command_speed_m_s",
            "human_policy_delta_norm_m",
            "robot_policy_delta_norm_m",
            "blended_command_delta_norm_m",
            "command_dt_s",
            "actual_host_dt_s",
            "plan_cursor",
            "next_plan_cursor",
            "segment_index",
            "segment_fraction",
            "source_segment_speed_m_s",
            "interpolation_dt_s",
            "command_mode",
            "alpha_h",
            "alpha_r",
            "disagreement_N",
            "force_parallel_N",
            "force_pos_N",
            "force_opp_N",
            "force_perp_N",
            "robot_motion_norm_m",
            "full_disagreement",
            "human_activity_seen",
            "release_candidate",
            "release_hold_ms",
            "human_release_detected",
            "belief_frozen",
            "active_goal_id",
            "active_goal_position",
            "locked_goal_id",
            "goal_commit_reason",
            "committed_belief",
            "goal_generation_id",
            "override_counter",
            "full_override_triggered",
        ]
        for goal_id in self.goal_ids:
            fieldnames.extend([f"logit_{goal_id}", f"prob_{goal_id}", f"belief_{goal_id}"])
        fieldnames.extend([
            "winner",
            "confidence",
            "margin",
            "entropy_norm",
            "stable_duration",
            "locked_goal",
        ])
        self._file = self.csv_path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        self._writer.writeheader()

    def log(self, snapshot, output, scheduled_time, actual_start_time, actual_end_time):
        if self._writer is None:
            self.open()
        timing = output.get("timing", {})
        row = {
            "timestamp": f"{snapshot.timestamp:.9f}",
            "elapsed_time": f"{snapshot.elapsed_time:.9f}",
            "state": output.get("state", snapshot.state),
            "tcp_x": f"{snapshot.tcp_position[0]:.9f}",
            "tcp_y": f"{snapshot.tcp_position[1]:.9f}",
            "tcp_z": f"{snapshot.tcp_position[2]:.9f}",
            "force_x": f"{snapshot.force[0]:.9f}",
            "force_y": f"{snapshot.force[1]:.9f}",
            "force_z": f"{snapshot.force[2]:.9f}",
            "force_norm": f"{float((snapshot.force ** 2).sum() ** 0.5):.9f}",
            "module1_latency_ms": f"{timing.get('module1_latency_ms', 0.0):.6f}",
            "module2_latency_ms": f"{timing.get('module2_latency_ms', 0.0):.6f}",
            "belief_latency_ms": f"{timing.get('belief_latency_ms', 0.0):.6f}",
            "total_latency_ms": f"{timing.get('total_inference_latency_ms', 0.0):.6f}",
            "deadline_miss": int(bool(timing.get("deadline_miss", False))),
            "winner": "",
            "confidence": "",
            "margin": "",
            "entropy_norm": "",
            "stable_duration": "",
            "locked_goal": "",
            "module3_latency_ms": f"{timing.get('module3_latency_ms', 0.0):.6f}",
            "module3_plan_id": "",
            "module3_plan_age_steps": "",
            "module3_plan_age_ms": "",
            "module3_plan_remaining_steps": "",
            "human_policy_speed_m_s": "",
            "robot_policy_speed_m_s": "",
            "blended_command_speed_m_s": "",
            "human_policy_delta_norm_m": "",
            "robot_policy_delta_norm_m": "",
            "blended_command_delta_norm_m": "",
            "command_dt_s": "",
            "actual_host_dt_s": "",
            "plan_cursor": "",
            "next_plan_cursor": "",
            "segment_index": "",
            "segment_fraction": "",
            "source_segment_speed_m_s": "",
            "interpolation_dt_s": "",
            "command_mode": "",
            "alpha_h": "",
            "alpha_r": "",
            "disagreement_N": "",
            "force_parallel_N": "",
            "force_pos_N": "",
            "force_opp_N": "",
            "force_perp_N": "",
            "robot_motion_norm_m": "",
            "full_disagreement": "",
            "human_activity_seen": "",
            "release_candidate": "",
            "release_hold_ms": "",
            "human_release_detected": "",
            "belief_frozen": "",
            "active_goal_id": "",
            "active_goal_position": "",
            "locked_goal_id": "",
            "goal_commit_reason": "",
            "committed_belief": "",
            "goal_generation_id": "",
            "override_counter": "",
            "full_override_triggered": "",
        }
        module2 = output.get("module2") or {}
        belief = output.get("belief") or {}
        logits = module2.get("logits", [])
        probs = module2.get("probs", [])
        beliefs = belief.get("belief", [])
        for index, goal_id in enumerate(self.goal_ids):
            row[f"logit_{goal_id}"] = f"{float(logits[index]):.9f}" if index < len(logits) else ""
            row[f"prob_{goal_id}"] = f"{float(probs[index]):.9f}" if index < len(probs) else ""
            row[f"belief_{goal_id}"] = f"{float(beliefs[index]):.9f}" if index < len(beliefs) else ""
        if belief:
            row.update({
                "winner": belief.get("winner") or "",
                "confidence": f"{float(belief.get('confidence', 0.0)):.9f}",
                "margin": f"{float(belief.get('margin', 0.0)):.9f}",
                "entropy_norm": f"{float(belief.get('entropy', 0.0)):.9f}",
                "stable_duration": f"{float(belief.get('stable_duration', 0.0)):.9f}",
                "locked_goal": belief.get("locked_goal") or "",
            })
        module3 = output.get("module3") or {}
        if module3:
            row.update({
                "module3_plan_id": module3.get("plan_id", ""),
                "module3_plan_age_steps": module3.get("plan_age_steps", ""),
                "module3_plan_age_ms": f"{float(module3.get('plan_age_ms', 0.0)):.6f}",
                "module3_plan_remaining_steps": module3.get("plan_remaining_steps", ""),
            })
        command = output.get("command") or {}
        if command:
            row.update({
                "human_policy_speed_m_s": f"{float(command.get('human_policy_speed_m_s', 0.0)):.9f}",
                "robot_policy_speed_m_s": f"{float(command.get('robot_policy_speed_m_s', 0.0)):.9f}",
                "blended_command_speed_m_s": f"{float(command.get('blended_command_speed_m_s', 0.0)):.9f}",
                "human_policy_delta_norm_m": f"{float(command.get('human_policy_delta_norm_m', 0.0)):.9f}",
                "robot_policy_delta_norm_m": f"{float(command.get('robot_policy_delta_norm_m', 0.0)):.9f}",
                "blended_command_delta_norm_m": f"{float(command.get('blended_command_delta_norm_m', 0.0)):.9f}",
                "command_dt_s": f"{float(command.get('command_dt_s', 0.0)):.9f}",
                "actual_host_dt_s": (
                    ""
                    if command.get("actual_host_dt_s") is None
                    else f"{float(command.get('actual_host_dt_s', 0.0)):.9f}"
                ),
                "plan_cursor": (
                    ""
                    if command.get("plan_cursor") is None
                    else f"{float(command.get('plan_cursor', 0.0)):.9f}"
                ),
                "next_plan_cursor": (
                    ""
                    if command.get("next_plan_cursor") is None
                    else f"{float(command.get('next_plan_cursor', 0.0)):.9f}"
                ),
                "segment_index": command.get("segment_index", ""),
                "segment_fraction": (
                    ""
                    if command.get("segment_fraction") is None
                    else f"{float(command.get('segment_fraction', 0.0)):.9f}"
                ),
                "source_segment_speed_m_s": (
                    ""
                    if command.get("source_segment_speed_m_s") is None
                    else f"{float(command.get('source_segment_speed_m_s', 0.0)):.9f}"
                ),
                "interpolation_dt_s": (
                    ""
                    if command.get("interpolation_dt_s") is None
                    else f"{float(command.get('interpolation_dt_s', 0.0)):.9f}"
                ),
                "command_mode": command.get("command_mode", ""),
            })
        authority = output.get("authority") or {}
        if authority:
            row.update({
                "alpha_h": f"{float(authority.get('alpha_h', 0.0)):.9f}",
                "alpha_r": f"{float(authority.get('alpha_r', 0.0)):.9f}",
                "disagreement_N": f"{float(authority.get('disagreement_N', 0.0)):.9f}",
                "force_parallel_N": f"{float(authority.get('force_parallel_N', 0.0)):.9f}",
                "force_pos_N": f"{float(authority.get('force_pos_N', max(0.0, float(authority.get('force_parallel_N', 0.0))))):.9f}",
                "force_opp_N": f"{float(authority.get('force_opp_N', 0.0)):.9f}",
                "force_perp_N": f"{float(authority.get('force_perp_N', 0.0)):.9f}",
                "robot_motion_norm_m": f"{float(authority.get('robot_motion_norm_m', 0.0)):.9f}",
                "full_disagreement": int(bool(authority.get("full_disagreement", False))),
            })
        goal_commit = output.get("goal_commit") or {}
        if goal_commit:
            row.update({
                "human_activity_seen": int(bool(goal_commit.get("human_activity_seen", False))),
                "release_candidate": int(bool(goal_commit.get("release_candidate", False))),
                "release_hold_ms": f"{float(goal_commit.get('release_hold_ms', 0.0)):.6f}",
                "human_release_detected": int(bool(goal_commit.get("human_release_detected", False))),
                "belief_frozen": int(bool(goal_commit.get("belief_frozen", False))),
                "active_goal_id": goal_commit.get("active_goal_id") or "",
                "active_goal_position": json.dumps(goal_commit.get("active_goal_position"), ensure_ascii=False),
                "locked_goal_id": goal_commit.get("locked_goal_id") or "",
                "goal_commit_reason": goal_commit.get("goal_commit_reason") or "none",
                "committed_belief": json.dumps(goal_commit.get("committed_belief"), ensure_ascii=False),
                "goal_generation_id": goal_commit.get("goal_generation_id", ""),
                "override_counter": goal_commit.get("override_counter", ""),
                "full_override_triggered": int(bool(goal_commit.get("full_override_triggered", False))),
            })
        row["scheduled_time_monotonic"] = scheduled_time
        row["actual_start_time_monotonic"] = actual_start_time
        row["actual_end_time_monotonic"] = actual_end_time
        self._writer.writerow({key: row.get(key, "") for key in self._writer.fieldnames})
        self.rows.append(row)

    def close(self):
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None

    def save_metadata(self, extra=None):
        self._ensure_session_dir()
        payload = dict(self.metadata)
        if extra:
            payload.update(extra)
        with self.metadata_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False)

    def save_timing_summary(self):
        self._ensure_session_dir()
        def values(name):
            return [float(row[name]) for row in self.rows if row.get(name) not in ("", None)]

        def stats(name):
            series = values(name)
            if not series:
                return {"mean": None, "p95": None, "max": None}
            series = sorted(series)
            p95_index = min(len(series) - 1, int(round(0.95 * (len(series) - 1))))
            return {
                "mean": sum(series) / len(series),
                "p95": series[p95_index],
                "max": max(series),
            }

        summary = {
            "inference_count": len(self.rows),
            "deadline_miss_count": sum(int(row.get("deadline_miss", 0)) for row in self.rows),
            "module1_latency_ms": stats("module1_latency_ms"),
            "module2_latency_ms": stats("module2_latency_ms"),
            "total_latency_ms": stats("total_latency_ms"),
            "final_instant_probabilities": {
                goal_id: (
                    float(self.rows[-1].get(f"prob_{goal_id}"))
                    if self.rows and self.rows[-1].get(f"prob_{goal_id}") not in ("", None)
                    else None
                )
                for goal_id in self.goal_ids
            },
            "final_belief": {
                goal_id: (
                    float(self.rows[-1].get(f"belief_{goal_id}"))
                    if self.rows and self.rows[-1].get(f"belief_{goal_id}") not in ("", None)
                    else None
                )
                for goal_id in self.goal_ids
            },
            "locked_goal": self.rows[-1].get("locked_goal") if self.rows else None,
            "active_goal": self.rows[-1].get("active_goal_id") if self.rows else None,
            "goal_commit_reason": self.rows[-1].get("goal_commit_reason") if self.rows else None,
        }
        with self.summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")
        return summary
