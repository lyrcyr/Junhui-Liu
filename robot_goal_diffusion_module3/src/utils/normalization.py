from typing import Any, Dict, Iterable

import numpy as np


def _std(values, eps):
    return np.maximum(np.asarray(values, dtype=np.float32).std(axis=0), eps).astype(np.float32)


def compute_normalization_stats(datasets: Iterable[Any], eps: float = 1.0e-8):
    robot_delta = []
    goal_relative = []
    action = []
    for dataset in datasets:
        for idx in range(len(dataset)):
            item = dataset[idx]
            robot_delta.append(item["robot_delta_history"].numpy())
            goal_relative.append(item["goal_relative_history"].numpy())
            action.append(item["future_robot_delta"].numpy())
    if not robot_delta:
        raise RuntimeError("Cannot compute normalization stats from an empty train dataset.")
    return {
        "mode": "std_only",
        "eps": float(eps),
        "robot_delta_std": _std(np.concatenate(robot_delta, axis=0), eps),
        "goal_relative_std": _std(np.concatenate(goal_relative, axis=0), eps),
        "action_std": _std(np.concatenate(action, axis=0), eps),
    }


def normalize_sample(sample: Dict[str, np.ndarray], normalization: Dict[str, Any]):
    eps = float(normalization.get("eps", 1.0e-8))
    return {
        "robot_delta_history": sample["robot_delta_history"]
        / (np.asarray(normalization["robot_delta_std"], dtype=np.float32) + eps),
        "goal_relative_history": sample["goal_relative_history"]
        / (np.asarray(normalization["goal_relative_std"], dtype=np.float32) + eps),
        "future_robot_delta": sample["future_robot_delta"]
        / (np.asarray(normalization["action_std"], dtype=np.float32) + eps),
    }


def denormalize_action(action, normalization: Dict[str, Any]):
    std = np.asarray(normalization["action_std"], dtype=np.float32)
    if hasattr(action, "detach"):
        import torch

        return action * torch.as_tensor(std, dtype=action.dtype, device=action.device)
    return np.asarray(action, dtype=np.float32) * std


def to_serializable_stats(normalization: Dict[str, Any]):
    return {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in normalization.items()
    }


def from_serializable_stats(normalization: Dict[str, Any]):
    out = dict(normalization)
    for key in ["robot_delta_std", "goal_relative_std", "action_std"]:
        out[key] = np.asarray(out[key], dtype=np.float32)
    return out

