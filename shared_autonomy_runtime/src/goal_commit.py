from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReleaseState:
    human_activity_seen: bool
    release_candidate: bool
    release_hold_ms: float
    human_release_detected: bool
    activity_hold_ms: float


class HumanReleaseDetector:
    def __init__(self, cfg):
        self.enabled = bool(cfg.get("enabled", True))
        self.force_threshold_N = float(cfg.get("force_threshold_N", 2.0))
        self.hold_time_ms = float(cfg.get("hold_time_ms", 100.0))
        self.require_prior_human_activity = bool(cfg.get("require_prior_human_activity", True))
        self.activity_arm_force_N = float(cfg.get("activity_arm_force_N", 2.0))
        self.activity_arm_hold_ms = float(cfg.get("activity_arm_hold_ms", 100.0))
        self.human_activity_seen = False
        self.release_hold_ms = 0.0
        self.activity_hold_ms = 0.0
        self.last_state = ReleaseState(False, False, 0.0, False, 0.0)

    def reset(self, keep_activity=False):
        activity_seen = self.human_activity_seen if keep_activity else False
        self.human_activity_seen = activity_seen
        self.release_hold_ms = 0.0
        self.activity_hold_ms = 0.0
        self.last_state = ReleaseState(activity_seen, False, 0.0, False, 0.0)

    def update(self, force, dt_s, allow_activity=True, allow_release=True):
        if not self.enabled:
            self.last_state = ReleaseState(self.human_activity_seen, False, 0.0, False, self.activity_hold_ms)
            return self.last_state

        force_norm = float(np.linalg.norm(np.asarray(force, dtype=np.float32).reshape(3)))
        dt_ms = max(0.0, float(dt_s) * 1000.0)
        if allow_activity and force_norm > self.activity_arm_force_N:
            self.activity_hold_ms += dt_ms
            if self.activity_hold_ms >= self.activity_arm_hold_ms:
                self.human_activity_seen = True
        elif force_norm <= self.activity_arm_force_N:
            self.activity_hold_ms = 0.0

        release_candidate = force_norm <= self.force_threshold_N
        if allow_release and release_candidate:
            self.release_hold_ms += dt_ms
        else:
            self.release_hold_ms = 0.0
        release_detected = self.release_hold_ms >= self.hold_time_ms
        if self.require_prior_human_activity:
            release_detected = release_detected and self.human_activity_seen

        self.last_state = ReleaseState(
            human_activity_seen=self.human_activity_seen,
            release_candidate=release_candidate,
            release_hold_ms=self.release_hold_ms,
            human_release_detected=release_detected,
            activity_hold_ms=self.activity_hold_ms,
        )
        return self.last_state


def unique_top_belief(belief, goal_ids, tie_epsilon=1.0e-6, sum_tolerance=1.0e-3):
    belief = np.asarray(belief, dtype=np.float64).reshape(-1)
    goal_ids = list(goal_ids)
    if len(goal_ids) == 0 or belief.shape[0] != len(goal_ids):
        return None
    if not np.all(np.isfinite(belief)):
        return None
    total = float(belief.sum())
    if abs(total - 1.0) > float(sum_tolerance):
        return None
    order = np.argsort(belief)[::-1]
    if len(order) > 1 and abs(float(belief[order[0]] - belief[order[1]])) <= float(tie_epsilon):
        return None
    return int(order[0])
