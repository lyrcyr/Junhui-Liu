from dataclasses import dataclass

import numpy as np


def smoothstep(q):
    q = float(np.clip(q, 0.0, 1.0))
    return 3.0 * q * q - 2.0 * q * q * q


@dataclass(frozen=True)
class AuthorityOutput:
    alpha_h: float
    alpha_r: float
    disagreement_N: float
    force_parallel_N: float
    force_pos_N: float
    force_opp_N: float
    force_perp_N: float
    robot_motion_norm_m: float
    robot_direction: np.ndarray
    full_disagreement: bool


class AuthorityArbitrator:
    """Module 4 disagreement-based authority arbitration at 20 Hz."""

    def __init__(self, cfg):
        self.frequency_hz = float(cfg.get("frequency_hz", 20.0))
        self.robot_direction_horizon_ms = float(cfg.get("robot_direction_horizon_ms", 100.0))
        self.lateral_weight = float(cfg.get("lateral_weight", 0.5))
        self.positive_weight = float(cfg.get("positive_weight", 1.0))
        self.robot_motion_epsilon_m = float(cfg.get("robot_motion_epsilon_m", 0.0001))
        self.disagreement_dead_N = float(cfg.get("disagreement_dead_N", 2.0))
        self.disagreement_full_N = float(cfg.get("disagreement_full_N", 10.0))
        self.eps = float(cfg.get("eps", 1.0e-12))
        self._last_output = None

    def update(self, force_window, robot_future_delta):
        force_window = np.asarray(force_window, dtype=np.float32).reshape(-1, 3)
        force = force_window.mean(axis=0) if len(force_window) else np.zeros(3, dtype=np.float32)
        robot_future_delta = np.asarray(robot_future_delta, dtype=np.float32).reshape(-1, 3)
        robot_motion = robot_future_delta.sum(axis=0) if len(robot_future_delta) else np.zeros(3, dtype=np.float32)
        robot_motion_norm = float(np.linalg.norm(robot_motion))

        if robot_motion_norm < self.robot_motion_epsilon_m:
            direction = np.zeros(3, dtype=np.float32)
            force_parallel = 0.0
            force_pos = 0.0
            force_opp = 0.0
            force_perp = 0.0
            disagreement = float(np.linalg.norm(force))
        else:
            direction = robot_motion / (robot_motion_norm + self.eps)
            force_parallel = float(force.dot(direction))
            force_pos = max(0.0, force_parallel)
            force_opp = max(0.0, -force_parallel)
            force_perp_vec = force - force_parallel * direction
            force_perp = float(np.linalg.norm(force_perp_vec))
            disagreement = float(np.sqrt(
                force_opp * force_opp
                + self.lateral_weight * force_perp * force_perp
                + self.positive_weight * force_pos * force_pos
            ))

        denom = max(self.disagreement_full_N - self.disagreement_dead_N, self.eps)
        q = (disagreement - self.disagreement_dead_N) / denom
        alpha_h = smoothstep(q)
        output = AuthorityOutput(
            alpha_h=alpha_h,
            alpha_r=1.0 - alpha_h,
            disagreement_N=disagreement,
            force_parallel_N=force_parallel,
            force_pos_N=force_pos,
            force_opp_N=force_opp,
            force_perp_N=force_perp,
            robot_motion_norm_m=robot_motion_norm,
            robot_direction=direction.astype(np.float32),
            full_disagreement=disagreement >= self.disagreement_full_N,
        )
        self._last_output = output
        return output

    @property
    def last_output(self):
        return self._last_output
