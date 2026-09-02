import argparse
import json
import os
import sys
import time

MODULE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(MODULE_ROOT, ".."))
sys.path.insert(0, WORKSPACE_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from robot_goal_diffusion_module3.src.datasets.robot_goal_dataset import RobotGoalDataset, RobotGoalDatasetAdapter
from robot_goal_diffusion_module3.src.datasets.robot_goal_dataset import load_goal_definition
from robot_goal_diffusion_module3.src.models.build import build_model
from robot_goal_diffusion_module3.src.utils.checkpoint import load_checkpoint
from robot_goal_diffusion_module3.src.utils.config import device_from_cfg, ensure_dir, load_yaml, resolve_path
from robot_goal_diffusion_module3.src.utils.metrics import grouped_ade_fde
from robot_goal_diffusion_module3.src.utils.normalization import denormalize_action, from_serializable_stats


def reconstruct_past_positions(current_tcp, history_delta):
    positions_reversed = [current_tcp.cpu()]
    cursor = current_tcp.cpu().clone()
    for delta in reversed(history_delta.cpu()):
        cursor = cursor - delta
        positions_reversed.append(cursor.clone())
    return torch.stack(list(reversed(positions_reversed))[1:], dim=0)


def plot_sample(path, current_tcp, goal, history_delta, true_delta, pred_delta, title):
    current_tcp = current_tcp.cpu()
    goal = goal.cpu()
    past = reconstruct_past_positions(current_tcp, history_delta)
    true_future = current_tcp[None, :] + torch.cumsum(true_delta.cpu(), dim=0)
    pred_future = current_tcp[None, :] + torch.cumsum(pred_delta.cpu(), dim=0)
    plt.figure(figsize=(6, 5))
    plt.plot(past[:, 0], past[:, 1], label="Past")
    plt.plot(true_future[:, 0], true_future[:, 1], label="GT future")
    plt.plot(pred_future[:, 0], pred_future[:, 1], label="Pred future")
    plt.scatter([current_tcp[0]], [current_tcp[1]], label="Current TCP")
    plt.scatter([goal[0]], [goal[1]], label="Goal")
    plt.axis("equal")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_counterfactual(path, current_tcp, history_delta, goals, pred_deltas):
    current_tcp = current_tcp.cpu()
    past = reconstruct_past_positions(current_tcp, history_delta.cpu())
    plt.figure(figsize=(6, 5))
    plt.plot(past[:, 0], past[:, 1], color="black", label="Same past")
    plt.scatter([current_tcp[0]], [current_tcp[1]], color="black", label="Current TCP")
    for idx, (goal, pred_delta) in enumerate(zip(goals, pred_deltas)):
        goal = goal.cpu()
        future = current_tcp[None, :] + torch.cumsum(pred_delta.cpu(), dim=0)
        plt.plot(future[:, 0], future[:, 1], label=f"Pred G{idx + 1}")
        plt.scatter([goal[0]], [goal[1]], marker="x")
    plt.axis("equal")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Counterfactual goal sensitivity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


@torch.no_grad()
def evaluate(config_path, checkpoint_path=None, split="test"):
    cfg = load_yaml(config_path)
    device = device_from_cfg(cfg)
    checkpoint_path = checkpoint_path or str(resolve_path(cfg["paths"]["checkpoints"]) / "best.pt")
    if checkpoint_path is not None:
        raw_checkpoint_path = checkpoint_path
        checkpoint_path = str(resolve_path(checkpoint_path))
        if not os.path.exists(checkpoint_path) and os.path.exists(raw_checkpoint_path):
            checkpoint_path = raw_checkpoint_path
    model = build_model(cfg).to(device)
    checkpoint = load_checkpoint(checkpoint_path, model, optimizer=None, device=device)
    normalization = from_serializable_stats(checkpoint["normalization"])
    adapter = RobotGoalDatasetAdapter(cfg)
    goal_defs = load_goal_definition(str(resolve_path(cfg["data"]["goal_file"])))
    candidate_goals = torch.tensor(
        np.stack([item["position"] for item in goal_defs.values()], axis=0),
        dtype=torch.float32,
    )
    dataset = RobotGoalDataset(
        adapter.load_demonstrations(split),
        cfg["data"]["hist_len"],
        cfg["data"]["pred_len"],
        cfg["data"].get("stride_steps", 10),
        normalization=normalization,
        max_samples=cfg["data"].get("max_samples_per_split"),
    )
    loader = DataLoader(dataset, batch_size=int(cfg["eval"]["batch_size"]), shuffle=False)
    model.eval()
    all_pred = []
    all_true = []
    all_dist = []
    inference_time_s = 0.0
    inference_samples = 0
    fig_dir = resolve_path(cfg["paths"]["figures"])
    eval_dir = resolve_path(cfg["paths"]["eval"])
    ensure_dir(fig_dir)
    ensure_dir(eval_dir)
    vis_left = int(cfg["eval"].get("num_visualizations", 0))
    steps = int(cfg["inference"].get("ddim_steps", 1))
    eta = float(cfg["inference"].get("eta", 0.0))
    for batch_idx, batch in enumerate(loader):
        condition_input = batch["condition_input"].to(device)
        global_cond = model.condition_encoder(condition_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        pred_norm = model.diffusion.ddim_sample(
            global_cond,
            horizon=int(cfg["data"]["pred_len"]),
            traj_dim=int(cfg["data"]["traj_dim"]),
            steps=steps,
            eta=eta,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_time_s += time.perf_counter() - start_time
        inference_samples += int(condition_input.shape[0])
        true_norm = batch["future_robot_delta"].to(device)
        pred = denormalize_action(pred_norm, normalization)
        true = denormalize_action(true_norm, normalization)
        history_delta = denormalize_action(batch["robot_delta_history"].to(device), normalization)
        all_pred.append(pred.cpu())
        all_true.append(true.cpu())
        all_dist.append(batch["goal_distance"].cpu())
        if vis_left > 0:
            take = min(vis_left, pred.shape[0])
            for i in range(take):
                plot_sample(
                    fig_dir / f"{split}_sample_{batch_idx:03d}_{i:02d}.png",
                    batch["current_tcp"][i],
                    batch["goal_position"][i],
                    history_delta[i].cpu(),
                    true[i].cpu(),
                    pred[i].cpu(),
                    f"{split} sample",
                )
            vis_left -= take
        if batch_idx == 0 and len(candidate_goals) > 1:
            sample_idx = 0
            current_tcp = batch["current_tcp"][sample_idx]
            hist_delta = history_delta[sample_idx].cpu()
            past = reconstruct_past_positions(current_tcp, hist_delta)
            goals = candidate_goals[: min(3, len(candidate_goals))]
            cf_conditions = []
            robot_delta_std = torch.tensor(normalization["robot_delta_std"], dtype=torch.float32)
            goal_relative_std = torch.tensor(normalization["goal_relative_std"], dtype=torch.float32)
            for goal in goals:
                robot_delta_norm = hist_delta / robot_delta_std
                goal_relative_norm = (goal[None, :] - past) / goal_relative_std
                cf_conditions.append(torch.cat([robot_delta_norm, goal_relative_norm], dim=-1))
            cf_condition = torch.stack(cf_conditions, dim=0).to(device)
            cf_global = model.condition_encoder(cf_condition)
            cf_pred_norm = model.diffusion.ddim_sample(
                cf_global,
                horizon=int(cfg["data"]["pred_len"]),
                traj_dim=int(cfg["data"]["traj_dim"]),
                steps=steps,
                eta=eta,
            )
            cf_pred = denormalize_action(cf_pred_norm, normalization)
            plot_counterfactual(
                fig_dir / f"{split}_counterfactual_goal_sensitivity.png",
                current_tcp,
                hist_delta,
                goals,
                cf_pred.cpu(),
            )
        if cfg["eval"].get("max_batches") is not None and batch_idx + 1 >= int(cfg["eval"]["max_batches"]):
            break
    pred_delta = torch.cat(all_pred, dim=0)
    true_delta = torch.cat(all_true, dim=0)
    goal_distance = torch.cat(all_dist, dim=0)
    metrics = grouped_ade_fde(
        pred_delta,
        true_delta,
        goal_distance,
        near_threshold=float(cfg["eval"].get("near_threshold_m", 0.10)),
        middle_threshold=float(cfg["eval"].get("middle_threshold_m", 0.30)),
    )
    metrics["inference"] = {
        "device": str(device),
        "ddim_steps": steps,
        "num_samples": inference_samples,
        "total_time_s": inference_time_s,
        "avg_time_ms_per_sample": (inference_time_s / max(inference_samples, 1)) * 1000.0,
        "avg_time_ms_per_batch": (inference_time_s / max(len(all_pred), 1)) * 1000.0,
    }
    for row in metrics.values():
        if "ade_m" in row and row["ade_m"] is not None:
            row["ade_mm"] = row["ade_m"] * 1000.0
            row["fde_mm"] = row["fde_m"] * 1000.0
    with open(eval_dir / f"{split}_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    evaluate(args.config, args.checkpoint, args.split)
