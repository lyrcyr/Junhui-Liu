import os

import numpy as np
import torch


def smoothness_loss(trajectory):
    """Per-trajectory mean squared discrete second difference."""
    second_difference = trajectory[:, 2:] - 2.0 * trajectory[:, 1:-1] + trajectory[:, :-2]
    return second_difference.square().mean(dim=(1, 2))


def optimize_trajectory_batch(
    trajectory,
    num_steps=50,
    learning_rate=0.1,
    weight_decay=0.0,
    stationary_radius_mm=0.1,
):
    """Smooth batched absolute positions while keeping first/last points fixed."""
    if trajectory.ndim != 3 or trajectory.shape[1] < 3:
        raise ValueError(
            "trajectory must have shape [B, H, D] with H >= 3, "
            f"got {tuple(trajectory.shape)}"
        )

    displacement = torch.linalg.norm(
        trajectory - trajectory[:, :1],
        dim=-1,
    )
    optimize_mask = displacement.amax(dim=1) > stationary_radius_mm
    result = trajectory.detach().clone()
    if not torch.any(optimize_mask):
        return result, optimize_mask

    with torch.enable_grad():
        selected = trajectory[optimize_mask]
        fixed_start = selected[:, :1].detach()
        fixed_end = selected[:, -1:].detach()
        interior = torch.nn.Parameter(selected[:, 1:-1].detach().clone())
        optimizer = torch.optim.AdamW(
            [interior],
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        for _ in range(num_steps):
            optimizer.zero_grad()
            candidate = torch.cat((fixed_start, interior, fixed_end), dim=1)
            loss = smoothness_loss(candidate).mean()
            loss.backward()
            optimizer.step()

        result[optimize_mask] = torch.cat(
            (fixed_start, interior.detach(), fixed_end),
            dim=1,
        )
    return result, optimize_mask


def trajectory_to_normalized_action(current_position, future_positions, normalization):
    """Convert absolute future positions to normalized step-wise delta-x actions."""
    positions = torch.cat((current_position, future_positions), dim=1)
    raw_action = positions[:, 1:] - positions[:, :-1]

    if normalization.get("action_mode") == "linear":
        action_min = torch.as_tensor(
            normalization["action_min"],
            dtype=raw_action.dtype,
            device=raw_action.device,
        )
        action_max = torch.as_tensor(
            normalization["action_max"],
            dtype=raw_action.dtype,
            device=raw_action.device,
        )
        scale = (action_max - action_min).clamp_min(1e-6)
        return 2.0 * (raw_action - action_min) / scale - 1.0

    action_std = torch.as_tensor(
        normalization["action_std"],
        dtype=raw_action.dtype,
        device=raw_action.device,
    )
    return raw_action / action_std


def precompute_optimized_actions(
    dataset,
    output_path,
    device,
    num_steps=50,
    learning_rate=0.1,
    weight_decay=0.0,
    stationary_radius_mm=0.1,
    chunk_size=4096,
):
    """Optimize every dataset target window and save its raw delta-x actions."""
    all_actions = []
    all_traj_ids = []
    all_times = []

    for chunk_start in range(0, len(dataset.samples), chunk_size):
        chunk_samples = dataset.samples[chunk_start:chunk_start + chunk_size]
        current = []
        future = []
        for traj_id, t in chunk_samples:
            trajectory = dataset.trajectories[traj_id]["traj_raw"]
            current.append(trajectory[t:t + 1])
            future.append(trajectory[t + 1:t + 1 + dataset.pred_len])

        current_tensor = torch.from_numpy(np.stack(current)).to(device)
        future_tensor = torch.from_numpy(np.stack(future)).to(device)
        optimized, _ = optimize_trajectory_batch(
            future_tensor,
            num_steps=num_steps,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            stationary_radius_mm=stationary_radius_mm,
        )
        positions = torch.cat((current_tensor, optimized), dim=1)
        actions = positions[:, 1:] - positions[:, :-1]
        all_actions.append(actions.cpu().numpy().astype(np.float32))
        all_traj_ids.extend(traj_id for traj_id, _ in chunk_samples)
        all_times.extend(t for _, t in chunk_samples)

    optimized_actions = np.concatenate(all_actions, axis=0)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    np.savez_compressed(
        output_path,
        optimized_actions=optimized_actions,
        traj_ids=np.asarray(all_traj_ids, dtype=np.int64),
        times=np.asarray(all_times, dtype=np.int64),
        pred_len=np.asarray(dataset.pred_len, dtype=np.int64),
    )
    return optimized_actions
