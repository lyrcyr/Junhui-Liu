#!/usr/bin/env python3
import argparse
import csv
import math
from html import escape
from pathlib import Path


def read_rows(csv_path):
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return rows, reader.fieldnames or []


def goal_ids_from_fields(fields):
    return [name[len("prob_"):] for name in fields if name.startswith("prob_")]


def crop_rows_from_first_active_force(rows, epsilon=1e-9):
    for index, row in enumerate(rows):
        if abs(float(row["force_norm"])) > epsilon:
            return rows[index:], float(row["elapsed_time"])
    return rows, float(rows[0]["elapsed_time"])


def optional_float(row, name):
    value = row.get(name, "")
    if value in ("", None):
        return float("nan")
    return float(value)


def finite_series(rows, name):
    values = []
    for row in rows:
        value = optional_float(row, name)
        values.append(value)
    return values


def load_authority_plot_config(session_dir):
    config_path = session_dir / "online_eval_config.yaml"
    if not config_path.exists():
        return 0.5, 1.0, None, None
    try:
        import yaml

        with config_path.open("r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle) or {}
        authority = cfg.get("authority", {}) or {}
        return (
            float(authority.get("lateral_weight", 0.5)),
            float(authority.get("positive_weight", 1.0)),
            authority.get("disagreement_dead_N"),
            authority.get("disagreement_full_N"),
        )
    except Exception:
        return 0.5, 1.0, None, None


def weighted_perpendicular_series(rows, lateral_weight):
    scale = math.sqrt(max(float(lateral_weight), 0.0))
    return [scale * value for value in finite_series(rows, "force_perp_N")]


def positive_force_series(rows):
    if rows and "force_pos_N" in rows[0]:
        return finite_series(rows, "force_pos_N")
    return [max(0.0, value) for value in finite_series(rows, "force_parallel_N")]


def weighted_positive_series(rows, positive_weight):
    scale = math.sqrt(max(float(positive_weight), 0.0))
    return [scale * value for value in positive_force_series(rows)]


def write_svg_fallback(session_dir, rows, fieldnames):
    goal_ids = goal_ids_from_fields(fieldnames)
    lateral_weight, positive_weight, disagreement_dead_N, disagreement_full_N = load_authority_plot_config(session_dir)
    output_path = session_dir / "goal_probability_belief.svg"
    width = 1200
    height = 1620
    margin_left = 72
    margin_right = 32
    margin_top = 52
    panel_gap = 58
    panel_height = 180
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]

    if rows:
        rows, t0 = crop_rows_from_first_active_force(rows)
        times = [float(row["elapsed_time"]) - t0 for row in rows]
    else:
        times = [0.0, 1.0]

    max_time = max(times) if times else 1.0
    if max_time <= 0.0:
        max_time = 1.0

    def x_at(value):
        plot_width = width - margin_left - margin_right
        return margin_left + (float(value) / max_time) * plot_width

    def y_at(value, panel_top, ymax=1.0):
        if value != value:
            value = 0.0
        ymax = max(float(ymax), 1.0e-9)
        clamped = max(0.0, min(1.0, float(value) / ymax))
        return panel_top + (1.0 - clamped) * panel_height

    def path_for(values, panel_top, ymax=1.0):
        points = []
        for time_value, value in zip(times, values):
            if value != value:
                continue
            points.append(f"{x_at(time_value):.2f},{y_at(value, panel_top, ymax):.2f}")
        if len(points) < 2:
            return ""
        return " ".join(points)

    prob_top = margin_top
    belief_top = margin_top + panel_height + panel_gap
    force_top = belief_top + panel_height + panel_gap
    speed_top = force_top + panel_height + panel_gap
    authority_top = speed_top + panel_height + panel_gap
    disagreement_top = authority_top + panel_height + panel_gap
    latency_top = disagreement_top + panel_height + panel_gap
    legend_y = latency_top + panel_height + 42
    force_values = [float(row["force_norm"]) for row in rows] if rows else []
    speed_names = [
        "human_policy_speed_m_s",
        "source_segment_speed_m_s",
        "robot_policy_speed_m_s",
        "blended_command_speed_m_s",
    ]
    speed_values = []
    for name in speed_names:
        speed_values.extend(finite_series(rows, name) if rows else [])
    disagreement_values = []
    if rows:
        disagreement_values.extend(finite_series(rows, "disagreement_N"))
        disagreement_values.extend(finite_series(rows, "force_opp_N"))
        disagreement_values.extend(weighted_perpendicular_series(rows, lateral_weight))
        disagreement_values.extend(weighted_positive_series(rows, positive_weight))
        if disagreement_dead_N is not None:
            disagreement_values.append(float(disagreement_dead_N))
        if disagreement_full_N is not None:
            disagreement_values.append(float(disagreement_full_N))
    finite_force = [value for value in force_values if value == value]
    finite_speed = [value for value in speed_values if value == value]
    finite_disagreement = [value for value in disagreement_values if value == value]
    force_ymax = max(finite_force) if finite_force else 1.0
    speed_ymax = max(finite_speed) if finite_speed else 1.0
    disagreement_ymax = max(finite_disagreement) if finite_disagreement else 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}.axis{stroke:#222;stroke-width:1}.grid{stroke:#ddd;stroke-width:1}.series{fill:none;stroke-width:2}</style>',
    ]
    panels = (
        ("Instant Goal Probability", prob_top, 1.0, "probability"),
        ("Goal Belief", belief_top, 1.0, "belief"),
        ("Interaction Force", force_top, force_ymax, "N"),
        ("Policy Command Speed", speed_top, speed_ymax, "m/s"),
        ("Shared Control Authority", authority_top, 1.0, "alpha"),
        ("Shared Control Force Decomposition", disagreement_top, disagreement_ymax, "N"),
        ("Inference Latency", latency_top, 50.0, "ms"),
    )
    for title, panel_top, ymax, unit in panels:
        parts.append(f'<text x="{margin_left}" y="{panel_top - 22}" font-size="20">{escape(title)}</text>')
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            tick = fraction * ymax
            y = y_at(tick, panel_top, ymax)
            parts.append(f'<line class="grid" x1="{margin_left}" y1="{y:.2f}" x2="{width - margin_right}" y2="{y:.2f}"/>')
            parts.append(f'<text x="18" y="{y + 4:.2f}" font-size="13">{tick:.2f}</text>')
        parts.append(f'<line class="axis" x1="{margin_left}" y1="{panel_top}" x2="{margin_left}" y2="{panel_top + panel_height}"/>')
        parts.append(f'<line class="axis" x1="{margin_left}" y1="{panel_top + panel_height}" x2="{width - margin_right}" y2="{panel_top + panel_height}"/>')
        parts.append(f'<text x="{width - margin_right}" y="{panel_top - 22}" text-anchor="end" font-size="13">{escape(unit)}</text>')

    if not rows:
        parts.append(f'<text x="600" y="{prob_top + 130}" text-anchor="middle" font-size="18">No probability samples recorded</text>')
        parts.append(f'<text x="600" y="{belief_top + 130}" text-anchor="middle" font-size="18">No belief samples recorded</text>')
    for index, goal_id in enumerate(goal_ids):
        color = colors[index % len(colors)]
        prob_path = path_for(finite_series(rows, f"prob_{goal_id}") if rows else [], prob_top, 1.0)
        belief_path = path_for(finite_series(rows, f"belief_{goal_id}") if rows else [], belief_top, 1.0)
        if prob_path:
            parts.append(f'<polyline class="series" stroke="{color}" points="{prob_path}"/>')
        if belief_path:
            parts.append(f'<polyline class="series" stroke="{color}" points="{belief_path}"/>')
        legend_x = margin_left + index * 220
        parts.append(f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 32}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x + 40}" y="{legend_y + 5}" font-size="14">{escape(goal_id)}</text>')
    force_path = path_for(force_values, force_top, force_ymax)
    if force_path:
        parts.append(f'<polyline class="series" stroke="#d62728" points="{force_path}"/>')
    for index, (name, label) in enumerate((
        ("human_policy_speed_m_s", "Human policy"),
        ("source_segment_speed_m_s", "Source segment"),
        ("robot_policy_speed_m_s", "Robot policy"),
        ("blended_command_speed_m_s", "Blended command"),
    )):
        color = colors[(index + 2) % len(colors)]
        speed_path = path_for(finite_series(rows, name) if rows else [], speed_top, speed_ymax)
        if speed_path:
            parts.append(f'<polyline class="series" stroke="{color}" points="{speed_path}"/>')
        legend_x = margin_left + index * 260
        speed_legend_y = legend_y + 28
        parts.append(f'<line x1="{legend_x}" y1="{speed_legend_y}" x2="{legend_x + 32}" y2="{speed_legend_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x + 40}" y="{speed_legend_y + 5}" font-size="14">{escape(label)}</text>')
    for index, (name, label) in enumerate((
        ("alpha_h", "alpha_H"),
        ("alpha_r", "alpha_R"),
    )):
        color = colors[(index + 4) % len(colors)]
        path = path_for(finite_series(rows, name) if rows else [], authority_top, 1.0)
        if path:
            parts.append(f'<polyline class="series" stroke="{color}" points="{path}"/>')
        legend_x = margin_left + index * 180
        authority_legend_y = legend_y + 56
        parts.append(f'<line x1="{legend_x}" y1="{authority_legend_y}" x2="{legend_x + 32}" y2="{authority_legend_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x + 40}" y="{authority_legend_y + 5}" font-size="14">{escape(label)}</text>')
    disagreement_series = (
        (finite_series(rows, "disagreement_N") if rows else [], "C"),
        (finite_series(rows, "force_opp_N") if rows else [], "opposing"),
        (weighted_perpendicular_series(rows, lateral_weight) if rows else [], "weighted perpendicular"),
        (weighted_positive_series(rows, positive_weight) if rows else [], "weighted positive"),
    )
    for index, (values, label) in enumerate(disagreement_series):
        color = colors[(index + 1) % len(colors)]
        path = path_for(values, disagreement_top, disagreement_ymax)
        if path:
            parts.append(f'<polyline class="series" stroke="{color}" points="{path}"/>')
        legend_x = margin_left + index * 180
        disagreement_legend_y = legend_y + 84
        parts.append(f'<line x1="{legend_x}" y1="{disagreement_legend_y}" x2="{legend_x + 32}" y2="{disagreement_legend_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x + 40}" y="{disagreement_legend_y + 5}" font-size="14">{escape(label)}</text>')
    for value, label in (
        (disagreement_dead_N, "dead"),
        (disagreement_full_N, "full"),
    ):
        if value is None:
            continue
        y = y_at(float(value), disagreement_top, disagreement_ymax)
        parts.append(f'<line x1="{margin_left}" y1="{y:.2f}" x2="{width - margin_right}" y2="{y:.2f}" stroke="#444" stroke-dasharray="6 4" stroke-width="1"/>')
        parts.append(f'<text x="{width - margin_right - 6}" y="{y - 4:.2f}" text-anchor="end" font-size="12">{escape(label)} {float(value):.1f} N</text>')
    for index, (name, label) in enumerate((
        ("module1_latency_ms", "Module 1"),
        ("module2_latency_ms", "Module 2"),
        ("total_latency_ms", "Total"),
    )):
        color = colors[index % len(colors)]
        path = path_for(finite_series(rows, name) if rows else [], latency_top, 50.0)
        if path:
            parts.append(f'<polyline class="series" stroke="{color}" points="{path}"/>')
        legend_x = margin_left + index * 180
        latency_legend_y = legend_y + 112
        parts.append(f'<line x1="{legend_x}" y1="{latency_legend_y}" x2="{legend_x + 32}" y2="{latency_legend_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x + 40}" y="{latency_legend_y + 5}" font-size="14">{escape(label)}</text>')
    parts.append(f'<text x="600" y="1590" text-anchor="middle" font-size="14">Time (s), 0 to {max_time:.3f}</text>')
    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")
    return output_path


def add_event_markers(axis, rows, t0):
    previous_state = None
    previous_reason = "none"
    previous_active = ""
    previous_override = "0"
    for row in rows:
        state = row.get("state", "")
        reason = row.get("goal_commit_reason", "none") or "none"
        active_goal = row.get("active_goal_id", "") or ""
        override = row.get("full_override_triggered", "0") or "0"
        event = None
        if reason == "belief_lock" and previous_reason != "belief_lock":
            event = "BELIEF LOCK"
        elif reason == "human_release" and previous_reason != "human_release":
            event = "HUMAN RELEASE COMMIT"
        elif state == "SHARED_CONTROL" and previous_state != "SHARED_CONTROL":
            event = "M3 ACTIVE"
        elif override in {"1", "True", "true"} and previous_override not in {"1", "True", "true"}:
            event = "FULL OVERRIDE"
        elif state == "FRESH_HUMAN_WINDOW" and previous_state != "FRESH_HUMAN_WINDOW":
            event = "FRESH WINDOW START"
        elif state == "HUMAN_GUIDED" and previous_state == "FRESH_HUMAN_WINDOW":
            event = "REINFERENCE START"
        if event:
            event_time = float(row["elapsed_time"]) - t0
            axis.axvline(event_time, color="0.2", linestyle=":", linewidth=0.9)
            axis.text(event_time, 0.98, event, rotation=90, va="top", fontsize=8)
        previous_state = state
        previous_reason = reason
        previous_active = active_goal
        previous_override = override


def plot_session(session_dir):
    session_dir = Path(session_dir)
    rows, fieldnames = read_rows(session_dir / "inference_log.csv")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return write_svg_fallback(session_dir, rows, fieldnames)

    goal_ids = goal_ids_from_fields(fieldnames)
    fig, axes = plt.subplots(7, 1, figsize=(12, 17), sharex=True)

    if not rows:
        for axis in axes:
            axis.set_xlim(0.0, 1.0)
            axis.grid(True, alpha=0.3)
        axes[0].set_title("Instant Goal Probability")
        axes[0].set_ylim(-0.1, 1.1)
        axes[0].text(0.5, 0.5, "No probability samples recorded", ha="center", va="center")
        axes[1].set_title("Goal Belief")
        axes[1].set_ylim(-0.1, 1.1)
        axes[1].text(0.5, 0.5, "No belief samples recorded", ha="center", va="center")
        axes[2].set_title("Interaction Force")
        axes[2].set_ylabel("N")
        axes[3].set_title("Policy Command Speed")
        axes[3].set_ylabel("m/s")
        axes[4].set_title("Shared Control Authority")
        axes[4].set_ylabel("alpha")
        axes[5].set_title("Shared Control Disagreement")
        axes[5].set_ylabel("N")
        axes[6].set_title("Inference Latency")
        axes[6].set_xlabel("Time (s)")
        axes[6].set_ylabel("ms")
        fig.tight_layout()
        output_path = session_dir / "goal_probability_belief.png"
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    rows, t0 = crop_rows_from_first_active_force(rows)
    times = [float(row["elapsed_time"]) - t0 for row in rows]
    lateral_weight, positive_weight, disagreement_dead_N, disagreement_full_N = load_authority_plot_config(session_dir)

    for goal_id in goal_ids:
        axes[0].plot(times, [optional_float(row, f"prob_{goal_id}") for row in rows], label=f"P({goal_id})")
    axes[0].set_title("Instant Goal Probability")
    axes[0].set_ylim(-0.1, 1.1)
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    for goal_id in goal_ids:
        axes[1].plot(times, [optional_float(row, f"belief_{goal_id}") for row in rows], label=f"b({goal_id})")
    lock_rows = [row for row in rows if row.get("locked_goal")]
    if lock_rows:
        lock_time = float(lock_rows[0]["elapsed_time"]) - t0
        locked_goal = lock_rows[0]["locked_goal"]
        axes[1].axvline(lock_time, color="black", linestyle="--", linewidth=1.0)
        axes[1].text(lock_time, 0.95, f"Goal Lock: {locked_goal}", rotation=90, va="top")
    add_event_markers(axes[1], rows, t0)
    axes[1].set_title("Goal Belief")
    axes[1].set_ylim(-0.1, 1.1)
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(times, [float(row["force_norm"]) for row in rows], color="tab:red", label="||F_h||")
    axes[2].set_title("Interaction Force")
    axes[2].set_ylabel("N")
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(times, finite_series(rows, "human_policy_speed_m_s"), label="Human policy")
    axes[3].plot(times, finite_series(rows, "source_segment_speed_m_s"), label="Source segment")
    axes[3].plot(times, finite_series(rows, "robot_policy_speed_m_s"), label="Robot policy")
    axes[3].plot(times, finite_series(rows, "blended_command_speed_m_s"), label="Blended command")
    axes[3].set_title("Policy Command Speed")
    axes[3].set_ylabel("m/s")
    axes[3].legend(loc="best")
    axes[3].grid(True, alpha=0.3)

    axes[4].plot(times, finite_series(rows, "alpha_h"), label="alpha_H")
    axes[4].plot(times, finite_series(rows, "alpha_r"), label="alpha_R")
    axes[4].set_title("Shared Control Authority")
    axes[4].set_ylabel("alpha")
    axes[4].set_ylim(-0.1, 1.1)
    axes[4].legend(loc="best")
    axes[4].grid(True, alpha=0.3)

    axes[5].plot(times, finite_series(rows, "disagreement_N"), label="C")
    axes[5].plot(times, finite_series(rows, "force_opp_N"), label="opposing force")
    axes[5].plot(
        times,
        weighted_perpendicular_series(rows, lateral_weight),
        label=f"weighted perpendicular force (sqrt({lateral_weight:g})*perp)",
    )
    axes[5].plot(
        times,
        weighted_positive_series(rows, positive_weight),
        label=f"weighted positive force (sqrt({positive_weight:g})*positive)",
    )
    if disagreement_dead_N is not None:
        axes[5].axhline(float(disagreement_dead_N), color="black", linestyle=":", linewidth=1.0, label="dead threshold")
    if disagreement_full_N is not None:
        axes[5].axhline(float(disagreement_full_N), color="black", linestyle="--", linewidth=1.0, label="full threshold")
    axes[5].set_title("Shared Control Force Decomposition")
    axes[5].set_ylabel("N")
    axes[5].legend(loc="best")
    axes[5].grid(True, alpha=0.3)

    axes[6].plot(times, [float(row["module1_latency_ms"]) for row in rows], label="Module 1")
    axes[6].plot(times, [float(row["module2_latency_ms"]) for row in rows], label="Module 2")
    axes[6].plot(times, [float(row["total_latency_ms"]) for row in rows], label="Total")
    axes[6].axhline(50.0, color="black", linestyle="--", linewidth=1.0, label="50 ms deadline")
    axes[6].set_title("Inference Latency")
    axes[6].set_xlabel("Time (s)")
    axes[6].set_ylabel("ms")
    axes[6].legend(loc="best")
    axes[6].grid(True, alpha=0.3)

    fig.tight_layout()
    output_path = session_dir / "goal_probability_belief.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    args = parser.parse_args()
    output_path = plot_session(args.session)
    print(f"Saved plot: {output_path}")


if __name__ == "__main__":
    main()
