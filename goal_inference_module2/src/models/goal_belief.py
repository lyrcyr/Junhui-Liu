import math

import torch


class GoalBeliefTracker:
    """Online probability-EMA belief tracker keyed by stable external goal IDs.

    GoalInferenceNet produces an instant probability p_t. This class maintains a
    separate belief b_t:

        b_t = (1 - alpha) * b_{t-1} + alpha * p_t

    The initial belief is always uniform over currently valid goals.
    """

    def __init__(
        self,
        update_mode="probability_ema",
        ema_alpha=0.20,
        confidence_threshold=0.80,
        margin_threshold=0.25,
        stable_time=0.30,
        stable_steps=3,
        lock_enabled=True,
        **_unused_legacy_kwargs,
    ):
        if update_mode != "probability_ema":
            raise ValueError("Only update_mode='probability_ema' is supported in simple V1.")
        self.update_mode = update_mode
        self.ema_alpha = float(ema_alpha)
        self.confidence_threshold = float(confidence_threshold)
        self.margin_threshold = -float("inf") if margin_threshold is None else float(margin_threshold)
        self.stable_time = None if stable_time is None else float(stable_time)
        self.stable_steps = int(stable_steps)
        self.lock_enabled = bool(lock_enabled)
        if not 0.0 <= self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in [0, 1].")
        self.reset()

    def reset(self, goal_ids=None, goal_mask=None):
        self.belief_by_id = {}
        self.locked_goal_id = None
        self._stable_goal_id = None
        self._stable_count = 0
        self._stable_since = None
        if goal_ids is not None:
            self._init_uniform(goal_ids, goal_mask)
        return self.state(goal_ids, goal_mask) if goal_ids is not None else None

    @property
    def is_locked(self):
        return self.locked_goal_id is not None

    def _valid_mask(self, goal_ids, goal_mask=None):
        if len(goal_ids) == 0:
            raise ValueError("goal_ids must contain at least one candidate.")
        if goal_mask is None:
            return [True for _ in goal_ids]
        mask = torch.as_tensor(goal_mask, dtype=torch.bool).flatten().tolist()
        if len(mask) != len(goal_ids):
            raise ValueError("goal_mask length must match goal_ids length.")
        if not any(mask):
            raise ValueError("goal_mask must contain at least one valid candidate.")
        return [bool(v) for v in mask]

    def _init_uniform(self, goal_ids, goal_mask=None):
        valid = self._valid_mask(goal_ids, goal_mask)
        valid_count = sum(valid)
        self.belief_by_id = {
            goal_id: (1.0 / valid_count if is_valid else 0.0)
            for goal_id, is_valid in zip(goal_ids, valid)
        }

    def _belief_tensor(self, goal_ids, goal_mask=None):
        valid = self._valid_mask(goal_ids, goal_mask)
        if set(self.belief_by_id) != set(goal_ids):
            self._init_uniform(goal_ids, goal_mask)
        values = torch.tensor(
            [self.belief_by_id.get(goal_id, 0.0) for goal_id in goal_ids],
            dtype=torch.float32,
        )
        mask = torch.tensor(valid, dtype=torch.bool)
        values = values.masked_fill(~mask, 0.0)
        denom = values.sum().clamp_min(1e-12)
        return values / denom, mask

    def update(self, probs, goal_ids, timestamp=None, goal_mask=None):
        if self.lock_enabled and self.is_locked:
            return self.state(goal_ids, goal_mask)
        if len(goal_ids) == 0:
            raise ValueError("goal_ids must contain at least one candidate.")

        probs = torch.as_tensor(probs, dtype=torch.float32).detach().cpu().flatten()
        if probs.numel() != len(goal_ids):
            raise ValueError("probs length must match goal_ids length.")

        prev_belief, mask = self._belief_tensor(goal_ids, goal_mask)
        probs = probs.masked_fill(~mask, 0.0)
        probs = probs / probs.sum().clamp_min(1e-12)
        belief = (1.0 - self.ema_alpha) * prev_belief + self.ema_alpha * probs
        belief = belief.masked_fill(~mask, 0.0)
        belief = belief / belief.sum().clamp_min(1e-12)
        self.belief_by_id = {
            goal_id: float(value)
            for goal_id, value in zip(goal_ids, belief.tolist())
        }

        state = self.state(goal_ids, goal_mask)
        best_goal_id = state["best_goal_id"]
        if state["confidence"] > self.confidence_threshold and state["margin"] >= self.margin_threshold:
            if best_goal_id == self._stable_goal_id:
                self._stable_count += 1
            else:
                self._stable_goal_id = best_goal_id
                self._stable_count = 1
                self._stable_since = timestamp
            time_ok = False
            if self.stable_time is not None and timestamp is not None and self._stable_since is not None:
                time_ok = float(timestamp) - float(self._stable_since) >= self.stable_time
            step_ok = self.stable_time is None and self._stable_count >= self.stable_steps
            if self.lock_enabled and (time_ok or step_ok):
                self.locked_goal_id = best_goal_id
        else:
            self._stable_goal_id = None
            self._stable_count = 0
            self._stable_since = None
        return self.state(goal_ids, goal_mask)

    def state(self, goal_ids=None, goal_mask=None):
        if goal_ids is None:
            goal_ids = list(self.belief_by_id)
        goal_ids = list(goal_ids)
        if not goal_ids:
            return {
                "goal_ids": [],
                "belief": torch.empty(0, dtype=torch.float32),
                "probs": torch.empty(0, dtype=torch.float32),
                "best_goal_id": None,
                "winner": None,
                "confidence": 0.0,
                "margin": 0.0,
                "entropy_norm": 0.0,
                "entropy": 0.0,
                "stable_goal_id": self._stable_goal_id,
                "stable_count": self._stable_count,
                "stable_since": self._stable_since,
                "stable_duration": 0.0,
                "locked_goal_id": self.locked_goal_id,
                "locked_goal": self.locked_goal_id,
                "is_locked": self.is_locked,
            }

        belief, mask = self._belief_tensor(goal_ids, goal_mask)
        valid_belief = belief[mask]
        sorted_probs, sorted_idx = torch.sort(valid_belief, descending=True)
        valid_indices = torch.arange(len(goal_ids))[mask]
        best_index = int(valid_indices[int(sorted_idx[0])]) if sorted_idx.numel() else None
        confidence = float(sorted_probs[0]) if sorted_probs.numel() else 0.0
        second = float(sorted_probs[1]) if sorted_probs.numel() > 1 else 0.0
        entropy = float(-(valid_belief * torch.log(valid_belief.clamp_min(1e-12))).sum())
        entropy_norm = entropy / math.log(int(mask.sum())) if int(mask.sum()) > 1 else 0.0
        best_goal_id = goal_ids[best_index] if best_index is not None else None
        return {
            "goal_ids": goal_ids,
            "belief": belief,
            "probs": belief,
            "best_goal_id": best_goal_id,
            "winner": best_goal_id,
            "confidence": confidence,
            "margin": confidence - second,
            "entropy_norm": entropy_norm,
            "entropy": entropy_norm,
            "stable_goal_id": self._stable_goal_id,
            "stable_count": self._stable_count,
            "stable_since": self._stable_since,
            "stable_duration": 0.0,
            "locked_goal_id": self.locked_goal_id,
            "locked_goal": self.locked_goal_id,
            "is_locked": self.is_locked,
        }
