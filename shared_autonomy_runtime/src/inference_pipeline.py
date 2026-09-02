import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from goal_inference_module2.src.models.goal_belief import GoalBeliefTracker  # noqa: E402
from goal_inference_module2.src.models.goal_inference import GoalInferenceNet  # noqa: E402
from intent_shared.module1_bridge import (  # noqa: E402
    build_module1_models,
    load_module1_checkpoint,
    load_yaml,
    predict_module1_delta_m,
)


def checkpoint_epoch(path, prefix):
    stem = Path(path).stem
    if not stem.startswith(prefix):
        return -1
    try:
        return int(stem[len(prefix):])
    except ValueError:
        return -1


def latest_checkpoint(directory, prefix):
    directory = Path(directory)
    candidates = sorted(directory.glob(f"{prefix}*.pt"), key=lambda path: checkpoint_epoch(path, prefix))
    if not candidates:
        return None
    return candidates[-1]


def build_goal_net(cfg, device):
    goal_cfg = cfg.get("goal_inference", {})
    trajectory_cfg = goal_cfg.get("trajectory", cfg.get("trajectory", {}))
    scorer_cfg = goal_cfg.get("scorer", cfg.get("scorer", {}))
    normalization_cfg = goal_cfg.get("normalization", cfg.get("normalization", {}))
    return GoalInferenceNet(
        num_sample_points=trajectory_cfg.get("num_sample_points", 10),
        trajectory_position_scale=trajectory_cfg.get(
            "position_scale",
            normalization_cfg.get("trajectory_position_scale", 0.8),
        ),
        scorer_hidden_dims=scorer_cfg.get("hidden_dims", [64, 32]),
        eps=goal_cfg.get("eps", 1e-8),
    ).to(device)


class RobotPolicyInterface:
    """Reserved Module 3 integration point."""

    def update(self, pipeline_output):
        raise NotImplementedError


class InferencePipeline:
    def __init__(self, cfg, dry_run=False):
        self.cfg = cfg
        self.dry_run = bool(dry_run)
        runtime_cfg = cfg["runtime"]
        self.history_steps = int(runtime_cfg["history_steps"])
        self.inference_period_s = 1.0 / float(runtime_cfg["inference_rate_hz"])
        self.device = cfg.get("runtime", {}).get("device", "cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"

        self.module1_cfg = load_yaml(self._resolve(cfg["module1"]["config"]))
        self.module1_root = self._resolve(cfg["module1"]["config"]).parent.parent
        self.module1_pred_len = int(self.module1_cfg["data"]["pred_len"])
        self.module1_hist_len = int(self.module1_cfg["data"]["hist_len"])
        self.module1_sample_interval_ms = float(self.module1_cfg["data"].get("sample_interval_ms", 10))
        self.module1_prediction_horizon_s = self.module1_pred_len * self.module1_sample_interval_ms / 1000.0
        self.module1_checkpoint_path = self._module1_checkpoint()

        self.condition_encoder, self.diffusion = build_module1_models(self.module1_cfg, self.device)
        self.module1_checkpoint = load_module1_checkpoint(
            self.module1_checkpoint_path,
            self.condition_encoder,
            self.diffusion,
            self.device,
        )
        self._freeze(self.condition_encoder)
        self._freeze(self.diffusion)

        self.module2_cfg = load_yaml(self._resolve(cfg["module2"]["config"]))
        self.module2_root = self._resolve(cfg["module2"]["config"]).parent.parent
        self.module2_checkpoint_path = self._module2_checkpoint()
        self.goal_net = build_goal_net(self.module2_cfg, self.device)
        self.untrained_module2 = self.module2_checkpoint_path is None
        if self.module2_checkpoint_path is not None:
            checkpoint = torch.load(self.module2_checkpoint_path, map_location=self.device, weights_only=False)
            self.goal_net.load_state_dict(checkpoint["goal_inference"])
        self.goal_net.eval()
        self._freeze(self.goal_net)

        belief_cfg = cfg.get("belief_tracker", {})
        self.initial_uniform_output = bool(belief_cfg.get("initial_uniform_output", False))
        self.initial_uniform_requires_active_force = bool(
            belief_cfg.get("initial_uniform_requires_active_force", False)
        )
        self.active_force_epsilon = float(belief_cfg.get("active_force_epsilon", 1e-9))
        self._emitted_initial_prior = False
        self.belief_tracker = GoalBeliefTracker(
            update_mode=belief_cfg.get("update_mode", "probability_ema"),
            ema_alpha=belief_cfg.get("ema_alpha", 0.20),
            confidence_threshold=belief_cfg.get("confidence_threshold", 0.90),
            margin_threshold=(
                -float("inf")
                if belief_cfg.get("margin_threshold", None) is None
                else belief_cfg.get("margin_threshold", 0.25)
            ),
            stable_steps=belief_cfg.get("stable_steps", 3),
            stable_time=belief_cfg.get("stable_time", 0.30),
            lock_enabled=belief_cfg.get("lock_enabled", True),
        )
        self.module3 = None

    def _resolve(self, path):
        path = Path(path)
        if path.is_absolute():
            return path
        return WORKSPACE_ROOT / path

    def _module1_checkpoint(self):
        checkpoint = self.cfg["module1"].get("checkpoint")
        if checkpoint:
            return self._resolve(checkpoint)
        checkpoints_dir = self.module1_root / self.module1_cfg["paths"]["checkpoints"]
        latest = latest_checkpoint(checkpoints_dir, "epoch_")
        if latest is None:
            raise FileNotFoundError(f"No Module 1 checkpoint found in {checkpoints_dir}")
        return latest

    def _module2_checkpoint(self):
        checkpoint = self.cfg["module2"].get("checkpoint")
        if checkpoint:
            return self._resolve(checkpoint)
        checkpoints_dir = self.module2_root / self.module2_cfg["paths"]["checkpoints"]
        latest = latest_checkpoint(checkpoints_dir, "goal_epoch_")
        if latest is not None:
            return latest
        if self.dry_run:
            return None
        raise FileNotFoundError(f"No Module 2 checkpoint found in {checkpoints_dir}")

    @staticmethod
    def _freeze(module):
        module.eval()
        for param in module.parameters():
            param.requires_grad_(False)

    def update(self, snapshot, candidate_goals):
        if self.belief_tracker.is_locked:
            return {
                "state": "GOAL_LOCKED_PENDING_M3",
                "module1": None,
                "module2": None,
                "belief": self._belief_output(candidate_goals, snapshot),
                "timing": {
                    "module1_latency_ms": 0.0,
                    "module2_latency_ms": 0.0,
                    "belief_latency_ms": 0.0,
                    "total_inference_latency_ms": 0.0,
                    "deadline_miss": False,
                },
                "module3": None,
            }
        if snapshot is None or snapshot.sample_count < self.history_steps:
            return {"state": "WARMUP", "module1": None, "module2": None, "belief": None, "module3": None}

        timings = {}
        total_start = time.perf_counter()
        goal_ids = [goal["id"] for goal in candidate_goals]
        goals = np.asarray([goal["position"] for goal in candidate_goals], dtype=np.float32)
        relative_goals_np = goals - snapshot.tcp_position[None, :]

        force = torch.as_tensor(snapshot.force_history[None, :, :], dtype=torch.float32, device=self.device)
        dforce = torch.as_tensor(snapshot.dforce_history[None, :, :], dtype=torch.float32, device=self.device)
        relative_goals = torch.as_tensor(relative_goals_np[None, :, :], dtype=torch.float32, device=self.device)
        goal_mask = torch.ones(relative_goals.shape[:2], dtype=torch.bool, device=self.device)

        module1_start = time.perf_counter()
        with torch.no_grad():
            _, pred_delta_m = predict_module1_delta_m(
                self.condition_encoder,
                self.diffusion,
                force,
                dforce,
                self.module1_checkpoint["normalization"],
                self.module1_pred_len,
                int(self.module1_cfg["data"]["traj_dim"]),
                int(self.module1_cfg["scheduler"].get("ddim_steps", 1)),
                float(self.module1_cfg["scheduler"].get("ddim_eta", 0.0)),
            )
        module1_end = time.perf_counter()
        timings["module1_latency_ms"] = (module1_end - module1_start) * 1000.0

        module2_start = time.perf_counter()
        with torch.no_grad():
            module2_output = self.goal_net(pred_delta_m, relative_goals, goal_mask)
        module2_end = time.perf_counter()
        timings["module2_latency_ms"] = (module2_end - module2_start) * 1000.0

        raw_logits = module2_output["masked_logits"][0].detach().cpu()
        raw_probs = module2_output["probs"][0].detach().cpu()
        active_force = float(np.linalg.norm(snapshot.force)) > self.active_force_epsilon
        initial_prior_allowed = active_force or not self.initial_uniform_requires_active_force
        use_initial_prior = (
            self.initial_uniform_output
            and not self._emitted_initial_prior
            and initial_prior_allowed
        )
        if use_initial_prior:
            probs_tensor = torch.full_like(raw_probs, 1.0 / max(len(goal_ids), 1))
            self._emitted_initial_prior = True
        else:
            probs_tensor = raw_probs

        belief_start = time.perf_counter()
        belief_state = self.belief_tracker.update(
            probs_tensor,
            goal_ids,
            timestamp=snapshot.elapsed_time,
        )
        belief_end = time.perf_counter()
        timings["belief_latency_ms"] = (belief_end - belief_start) * 1000.0
        timings["total_inference_latency_ms"] = (time.perf_counter() - total_start) * 1000.0
        timings["deadline_miss"] = timings["total_inference_latency_ms"] > (self.inference_period_s * 1000.0)

        logits = raw_logits.numpy().astype(float)
        probs = probs_tensor.numpy().astype(float)
        belief_probs = belief_state["belief"].detach().cpu().numpy().astype(float)

        return {
            "state": "HUMAN_GUIDED",
            "module1": {
                "pred_delta_shape": list(pred_delta_m.shape),
                "pred_len": self.module1_pred_len,
                "prediction_horizon_s": self.module1_prediction_horizon_s,
            },
            "module2": {
                "logits": logits,
                "probs": probs,
                "goal_ids": goal_ids,
                "untrained": self.untrained_module2,
            },
            "belief": {
                "belief": belief_probs,
                "winner": belief_state["best_goal_id"],
                "confidence": belief_state["confidence"],
                "margin": belief_state["margin"],
                "entropy": belief_state["entropy_norm"],
                "stable_duration": 0.0 if belief_state["stable_since"] is None else (
                    snapshot.elapsed_time - float(belief_state["stable_since"])
                ),
                "locked_goal": belief_state["locked_goal_id"],
            },
            "timing": timings,
            "module3": None,
        }

    def reset_belief(self, candidate_goals):
        goal_ids = [goal["id"] for goal in candidate_goals]
        self._emitted_initial_prior = False
        self.belief_tracker.reset(goal_ids)

    def _belief_output(self, candidate_goals, snapshot=None):
        goal_ids = [goal["id"] for goal in candidate_goals]
        state = self.belief_tracker.state(goal_ids)
        belief_probs = state["belief"].detach().cpu().numpy().astype(float)
        stable_duration = 0.0
        if snapshot is not None and state["stable_since"] is not None:
            stable_duration = snapshot.elapsed_time - float(state["stable_since"])
        return {
            "belief": belief_probs,
            "winner": state["best_goal_id"],
            "confidence": state["confidence"],
            "margin": state["margin"],
            "entropy": state["entropy_norm"],
            "stable_duration": stable_duration,
            "locked_goal": state["locked_goal_id"],
        }
