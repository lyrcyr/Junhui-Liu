import torch
import torch.nn as nn


class GoalScorer(nn.Module):
    """Shared tiny scorer applied independently to every candidate goal."""

    def __init__(self, input_dim=33, hidden_dims=(64, 32)):
        super().__init__()
        layers = []
        last_dim = int(input_dim)
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(last_dim, int(hidden_dim)))
            layers.append(nn.GELU())
            last_dim = int(hidden_dim)
        layers.append(nn.Linear(last_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, scorer_input):
        if scorer_input.ndim != 3:
            raise ValueError(f"Expected scorer_input [B,M,C], got {scorer_input.shape}")
        return self.net(scorer_input).squeeze(-1)


class GoalInferenceNet(nn.Module):
    """Simple V1 Module 2.

    Inputs are intentionally limited to:
    - Module 1 denormalized future Cartesian increments: pred_delta_m [B,T_pred,3]
    - candidate goal directions relative to current TCP: relative_goals [B,M,3]

    The network never receives Module 1 force features, absolute TCP position, goal
    distance, or hand-crafted geometry-distance descriptors.
    """

    def __init__(
        self,
        num_sample_points=10,
        trajectory_position_scale=0.8,
        scorer_hidden_dims=(64, 32),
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
        scorer_input_dim = self.num_sample_points * 3 + 3
        self.scorer = GoalScorer(
            input_dim=scorer_input_dim,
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

    def trajectory_feature(self, pred_rel_pos_m):
        sampled_traj, indices = self.sample_trajectory(pred_rel_pos_m)
        sampled_traj_norm = sampled_traj / self.trajectory_position_scale
        h_traj = sampled_traj_norm.reshape(sampled_traj_norm.shape[0], -1)
        return h_traj, sampled_traj, sampled_traj_norm, indices

    def goal_direction(self, relative_goals):
        if relative_goals.ndim != 3 or relative_goals.shape[-1] != 3:
            raise ValueError(f"Expected relative_goals [B,M,3], got {relative_goals.shape}")
        distance = torch.linalg.norm(relative_goals, dim=-1, keepdim=True)
        direction = relative_goals / (distance + self.eps)
        return torch.where(distance >= self.eps, direction, torch.zeros_like(direction))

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
        pred_rel_pos_m = torch.cumsum(pred_delta_m, dim=1)
        h_traj, sampled_traj, sampled_traj_norm, sample_indices = self.trajectory_feature(pred_rel_pos_m)
        goal_direction = self.goal_direction(relative_goals)

        h_traj_per_goal = h_traj[:, None, :].expand(-1, relative_goals.shape[1], -1)
        scorer_input = torch.cat([h_traj_per_goal, goal_direction], dim=-1)
        logits = self.scorer(scorer_input)
        masked_logits = logits.masked_fill(~goal_mask, torch.finfo(logits.dtype).min)
        probs = torch.softmax(masked_logits, dim=-1).masked_fill(~goal_mask, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(self.eps)

        return {
            "logits": logits,
            "masked_logits": masked_logits,
            "probs": probs,
            "pred_rel_pos_m": pred_rel_pos_m,
            "sampled_traj": sampled_traj,
            "sampled_traj_norm": sampled_traj_norm,
            "sample_indices": sample_indices,
            "h_traj": h_traj,
            "goal_direction": goal_direction,
            "scorer_input": scorer_input,
            "goal_mask": goal_mask,
        }
