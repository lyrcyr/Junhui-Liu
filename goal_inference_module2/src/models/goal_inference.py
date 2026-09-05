import torch
import torch.nn as nn


class GoalScorer(nn.Module):
    """Shared temporal scorer applied independently to every candidate goal."""

    def __init__(self, input_dim=6, hidden_dims=(64, 64)):
        super().__init__()
        layers = []
        last_dim = int(input_dim)
        for hidden_dim in hidden_dims:
            layers.append(nn.Conv1d(last_dim, int(hidden_dim), kernel_size=3, padding=1))
            layers.append(nn.GELU())
            last_dim = int(hidden_dim)
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Linear(last_dim, 1)

    def forward(self, candidate_input):
        if candidate_input.ndim != 3:
            raise ValueError(f"Expected candidate_input [N,T,6], got {candidate_input.shape}")
        if candidate_input.shape[-1] != 6:
            raise ValueError(f"Expected candidate_input feature dim 6, got {candidate_input.shape[-1]}")
        encoded = self.encoder(candidate_input.transpose(1, 2))
        pooled = encoded.mean(dim=-1)
        return self.head(pooled).squeeze(-1)


class GoalInferenceNet(nn.Module):
    """Module 2 goal scorer over Module 1 predicted future motion.

    Inputs are intentionally limited to:
    - Module 1 denormalized future Cartesian increments: pred_delta_m [B,T_pred,3]
    - candidate goals relative to current TCP: relative_goals [B,M,3]

    The network receives no absolute TCP or absolute goal positions. Candidate
    features are built as [delta_k, goal_i - predicted_position_k], preserving
    the goal-relative distance magnitude at every predicted future step.
    """

    def __init__(
        self,
        num_sample_points=10,
        trajectory_position_scale=0.8,
        scorer_hidden_dims=(64, 64),
        eps=1e-8,
        **_unused_legacy_kwargs,
    ):
        super().__init__()
        self.num_sample_points = int(num_sample_points)
        self.trajectory_position_scale = float(trajectory_position_scale)
        self.eps = float(eps)
        if self.num_sample_points <= 0:
            raise ValueError("num_sample_points must be positive.")
        if self.trajectory_position_scale <= 0:
            raise ValueError("trajectory_position_scale must be positive.")
        self.scorer = GoalScorer(
            input_dim=6,
            hidden_dims=tuple(scorer_hidden_dims),
        )

    def sample_trajectory(self, pred_rel_pos_m):
        if pred_rel_pos_m.ndim != 3 or pred_rel_pos_m.shape[-1] != 3:
            raise ValueError(f"Expected pred_rel_pos_m [B,T,3], got {pred_rel_pos_m.shape}")
        t_pred = int(pred_rel_pos_m.shape[1])
        if t_pred <= 0:
            raise ValueError("T_pred must be positive.")
        indices = torch.linspace(
            0,
            t_pred - 1,
            steps=self.num_sample_points,
            device=pred_rel_pos_m.device,
        ).round().long()
        return pred_rel_pos_m.index_select(dim=1, index=indices), indices

    def build_candidate_input(self, pred_delta_m, relative_goals):
        pred_rel_pos_m = torch.cumsum(pred_delta_m, dim=1)
        sampled_pred_delta_m, sample_indices = self.sample_trajectory(pred_delta_m)
        sampled_pred_rel_pos_m = pred_rel_pos_m.index_select(dim=1, index=sample_indices)
        num_goals = int(relative_goals.shape[1])
        goal_rel_future = (
            relative_goals[:, :, None, :]
            - sampled_pred_rel_pos_m[:, None, :, :]
        )
        pred_delta_expand = sampled_pred_delta_m[:, None, :, :].expand(
            -1,
            num_goals,
            -1,
            -1,
        )
        candidate_input = torch.cat(
            [
                pred_delta_expand,
                goal_rel_future,
            ],
            dim=-1,
        )
        return {
            "pred_rel_pos_m": pred_rel_pos_m,
            "sampled_pred_delta_m": sampled_pred_delta_m,
            "sampled_pred_rel_pos_m": sampled_pred_rel_pos_m,
            "goal_rel_future": goal_rel_future,
            "candidate_input": candidate_input,
            "sample_indices": sample_indices,
        }

    def forward(self, pred_delta_m, relative_goals, goal_mask=None):
        if pred_delta_m.ndim != 3 or pred_delta_m.shape[-1] != 3:
            raise ValueError(f"Expected pred_delta_m [B,T_pred,3], got {pred_delta_m.shape}")
        if relative_goals.ndim != 3 or relative_goals.shape[-1] != 3:
            raise ValueError(f"Expected relative_goals [B,M,3], got {relative_goals.shape}")
        if pred_delta_m.shape[0] != relative_goals.shape[0]:
            raise ValueError("pred_delta_m and relative_goals must share batch size.")

        if goal_mask is None:
            goal_mask = torch.ones(
                relative_goals.shape[:2],
                dtype=torch.bool,
                device=relative_goals.device,
            )
        else:
            goal_mask = goal_mask.to(device=relative_goals.device, dtype=torch.bool)
        if goal_mask.shape != relative_goals.shape[:2]:
            raise ValueError(f"Expected goal_mask {relative_goals.shape[:2]}, got {goal_mask.shape}")
        if torch.any(goal_mask.sum(dim=-1) == 0):
            raise ValueError("Each sample must contain at least one valid candidate goal.")

        model_dtype = next(self.parameters()).dtype
        relative_goals = relative_goals.to(dtype=model_dtype)
        pred_delta_m = pred_delta_m.to(device=relative_goals.device, dtype=model_dtype)
        features = self.build_candidate_input(pred_delta_m, relative_goals)
        candidate_input = features["candidate_input"]
        batch_size, num_goals, t_pred, feature_dim = candidate_input.shape
        flat_candidate_input = candidate_input.reshape(batch_size * num_goals, t_pred, feature_dim)
        logits = self.scorer(flat_candidate_input).reshape(batch_size, num_goals)
        masked_logits = logits.masked_fill(~goal_mask, torch.finfo(logits.dtype).min)
        probs = torch.softmax(masked_logits, dim=-1).masked_fill(~goal_mask, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(self.eps)

        return {
            "logits": logits,
            "masked_logits": masked_logits,
            "probs": probs,
            "pred_rel_pos_m": features["pred_rel_pos_m"],
            "sampled_pred_delta_m": features["sampled_pred_delta_m"],
            "sampled_pred_rel_pos_m": features["sampled_pred_rel_pos_m"],
            "goal_rel_future": features["goal_rel_future"],
            "candidate_input": candidate_input,
            "flat_candidate_input": flat_candidate_input,
            "sample_indices": features["sample_indices"],
            "goal_mask": goal_mask,
        }
