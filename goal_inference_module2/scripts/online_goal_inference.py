from enum import Enum
import os
import sys

MODULE2_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(MODULE2_ROOT, ".."))
sys.path.insert(0, WORKSPACE_ROOT)

import torch

from goal_inference_module2.src.models.goal_belief import GoalBeliefTracker


class AssistState(str, Enum):
    HUMAN_GUIDED = "HUMAN_GUIDED"
    HANDOVER = "HANDOVER"
    ROBOT_LED = "ROBOT_LED"
    OVERRIDE = "OVERRIDE"


class GoalInferenceStateMachine:
    def __init__(self, tracker=None, override_fresh_ms=500):
        self.tracker = tracker or GoalBeliefTracker()
        self.override_fresh_ms = int(override_fresh_ms)
        self.state = AssistState.HUMAN_GUIDED
        self.last_override_ms = None

    def reset(self):
        self.tracker.reset()
        self.state = AssistState.HUMAN_GUIDED
        self.last_override_ms = None

    def set_override(self, timestamp_ms):
        self.last_override_ms = int(timestamp_ms)
        self.tracker.reset()
        self.state = AssistState.OVERRIDE

    def step(self, timestamp_ms, probs=None, goal_ids=None):
        timestamp_ms = int(timestamp_ms)
        if self.state == AssistState.OVERRIDE:
            if self.last_override_ms is not None and (
                timestamp_ms - self.last_override_ms
            ) <= self.override_fresh_ms:
                return {"state": self.state, "belief": self.tracker.state(goal_ids)}
            self.reset()

        belief = self.tracker.state(goal_ids)
        if not self.tracker.is_locked and probs is not None and goal_ids is not None:
            belief = self.tracker.update(torch.as_tensor(probs), goal_ids)
        if belief["is_locked"]:
            self.state = AssistState.HANDOVER
        return {"state": self.state, "belief": belief}


@torch.no_grad()
def infer_goal_once(condition_encoder, diffusion_wrapper, goal_net, force, dforce, relative_goals, goal_mask):
    """Minimal online wrapper contract.

    diffusion_wrapper is expected to return denormalized physical deltas [B,T_pred,3].
    GoalInferenceNet deliberately never receives absolute TCP positions.
    """
    pred_delta_m = diffusion_wrapper(force, dforce)
    return goal_net(pred_delta_m, relative_goals, goal_mask)
