import torch


def ade_fde(pred_delta_m: torch.Tensor, true_delta_m: torch.Tensor):
    pred_rel = torch.cumsum(pred_delta_m, dim=1)
    true_rel = torch.cumsum(true_delta_m, dim=1)
    dist = torch.linalg.norm(pred_rel - true_rel, dim=-1)
    return dist.mean(dim=1), dist[:, -1]


def grouped_ade_fde(pred_delta_m, true_delta_m, goal_distance, near_threshold=0.10, middle_threshold=0.30):
    ade, fde = ade_fde(pred_delta_m, true_delta_m)
    groups = {
        "near": goal_distance < near_threshold,
        "middle": (goal_distance >= near_threshold) & (goal_distance < middle_threshold),
        "far": goal_distance >= middle_threshold,
    }
    out = {}
    for name, mask in groups.items():
        if mask.any():
            out[name] = {
                "count": int(mask.sum().item()),
                "ade_m": float(ade[mask].mean().item()),
                "fde_m": float(fde[mask].mean().item()),
            }
        else:
            out[name] = {"count": 0, "ade_m": None, "fde_m": None}
    out["overall"] = {
        "count": int(len(ade)),
        "ade_m": float(ade.mean().item()),
        "fde_m": float(fde.mean().item()),
    }
    return out

