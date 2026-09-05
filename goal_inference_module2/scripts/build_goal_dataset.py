import argparse
import glob
import os
import shutil
import sys

MODULE2_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(MODULE2_ROOT, ".."))
sys.path.insert(0, WORKSPACE_ROOT)
os.chdir(MODULE2_ROOT)

import numpy as np
import torch

from goal_inference_module2.src.datasets.goal_dataset import (
    GoalDatasetAdapter,
    GoalWindowDataset,
)
from intent_diffusion_xPrediction.src.datasets.trajectory_dataset import (
    normalize_delta_force,
    normalize_force,
)
from intent_shared.module1_bridge import (
    build_module1_models,
    ensure_dir,
    load_module1_checkpoint,
    load_yaml,
    predict_module1_delta_m,
    set_seed,
)


def require_goal_definition(cfg):
    goal_definition = cfg.get("goal_definition", {})
    if goal_definition.get("fixed_goals") is None and goal_definition.get("goal_file") is None:
        raise ValueError("Candidate goal definition is not configured.")


def find_latest_module1_checkpoint(module1_cfg_path):
    module1_root = os.path.abspath(os.path.join(os.path.dirname(module1_cfg_path), ".."))
    checkpoint_dir = os.path.join(module1_root, "outputs", "checkpoints")
    paths = sorted(glob.glob(os.path.join(checkpoint_dir, "epoch_*.pt")))
    if not paths:
        raise FileNotFoundError(f"No module1 epoch_*.pt checkpoints found in {checkpoint_dir}")

    def epoch_key(path):
        name = os.path.splitext(os.path.basename(path))[0]
        try:
            return int(name.split("_")[-1])
        except ValueError:
            return -1

    return max(paths, key=epoch_key)


def resolve_module1_checkpoint_path(cfg):
    checkpoint_path = cfg["module1"].get("checkpoint_path")
    if checkpoint_path and os.path.exists(checkpoint_path):
        return checkpoint_path

    if checkpoint_path:
        print(
            f"Configured module1 checkpoint does not exist: {checkpoint_path}. "
            "Using latest checkpoint instead."
        )

    latest = find_latest_module1_checkpoint(cfg["module1"]["config_path"])
    print(f"Using latest module1 checkpoint: {latest}")
    return latest


def validate_module1_checkpoint_matches_config(checkpoint, module1_cfg, checkpoint_path):
    checkpoint_cfg = checkpoint.get("config", {})
    checks = [
        ("data.hist_len", checkpoint_cfg.get("data", {}).get("hist_len"), module1_cfg["data"]["hist_len"]),
        ("data.pred_len", checkpoint_cfg.get("data", {}).get("pred_len"), module1_cfg["data"]["pred_len"]),
        ("data.force_dim", checkpoint_cfg.get("data", {}).get("force_dim"), module1_cfg["data"]["force_dim"]),
        ("data.traj_dim", checkpoint_cfg.get("data", {}).get("traj_dim"), module1_cfg["data"]["traj_dim"]),
        (
            "model.tcn_feature_dim",
            checkpoint_cfg.get("model", {}).get("tcn_feature_dim"),
            module1_cfg["model"].get("tcn_feature_dim"),
        ),
        (
            "model.condition_dim",
            checkpoint_cfg.get("model", {}).get("condition_dim"),
            module1_cfg["model"].get("condition_dim"),
        ),
    ]
    mismatches = [
        f"{name}: checkpoint={old}, config={new}"
        for name, old, new in checks
        if old is not None and old != new
    ]
    if mismatches:
        details = "\n  ".join(mismatches)
        raise RuntimeError(
            "Module1 checkpoint does not match the latest module1 config. "
            "Please train/export a matching module1 checkpoint or point module1.checkpoint_path "
            f"to a compatible checkpoint.\ncheckpoint: {checkpoint_path}\n  {details}"
        )


def save_cached_sample(output_dir, split, index, sample):
    split_dir = os.path.join(output_dir, split)
    ensure_dir(split_dir)
    path = os.path.join(split_dir, f"{index:08d}.npz")
    np.savez_compressed(path, **sample)


def clear_cached_split(output_dir, split):
    split_dir = os.path.join(output_dir, split)
    if os.path.isdir(split_dir):
        shutil.rmtree(split_dir)


@torch.no_grad()
def build_split_cache(
    split,
    dataset,
    condition_encoder,
    diffusion,
    normalization,
    cfg,
    module1_cfg,
    device,
    max_samples=None,
):
    condition_encoder.eval()
    diffusion.eval()
    for p in condition_encoder.parameters():
        p.requires_grad = False
    for p in diffusion.parameters():
        p.requires_grad = False

    cache_root = cfg["goal_data"]["cache_root"]
    sample_count = len(dataset) if max_samples is None else min(len(dataset), int(max_samples))
    for index in range(sample_count):
        item = dataset[index]
        force_np = normalize_force(
            item["force_history"].numpy(),
            normalization,
        ).astype(np.float32)
        dforce_np = normalize_delta_force(
            item["dforce_history"].numpy(),
            normalization,
        ).astype(np.float32)
        force = torch.from_numpy(force_np).unsqueeze(0).to(device)
        dforce = torch.from_numpy(dforce_np).unsqueeze(0).to(device)
        _, pred_delta_m_tensor = predict_module1_delta_m(
            condition_encoder=condition_encoder,
            diffusion=diffusion,
            force=force,
            dforce=dforce,
            ddim_steps=module1_cfg["scheduler"]["ddim_steps"],
            pred_len=module1_cfg["data"]["pred_len"],
            traj_dim=module1_cfg["data"]["traj_dim"],
            eta=module1_cfg["scheduler"].get("ddim_eta", 0.0),
            normalization=normalization,
        )
        payload = {
            "pred_delta_m": pred_delta_m_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32),
            "relative_goals": item["relative_goals"].numpy().astype(np.float32),
            "candidate_goals": item["candidate_goals"].numpy().astype(np.float32),
            "current_tcp": item["current_tcp"].numpy().astype(np.float32),
            "target_goal_index": np.asarray(int(item["target_goal_index"]), dtype=np.int64),
            "goal_ids": np.asarray(item["goal_ids"], dtype=object),
            "demo_id": np.asarray(str(item["demo_id"]), dtype=object),
            "timestamp": np.asarray(float(item["timestamp"]), dtype=np.float32),
            "module2_input_representation": np.asarray("future_relative_goal_v2", dtype=object),
        }
        save_cached_sample(cache_root, split, index, payload)
    print(f"Cached {sample_count} {split} samples under {cache_root}/{split}")


def main(config_path, max_samples_per_split=None):
    cfg = load_yaml(config_path)
    adapter = GoalDatasetAdapter(cfg)
    if not cfg.get("goal_data", {}).get("raw_root") and not any(
        cfg.get("goal_data", {}).get(name)
        for name in ["train_manifest", "val_manifest", "test_manifest"]
    ):
        raise FileNotFoundError(
            "Goal dataset has not been configured. "
            "Please set goal_data.raw_root or provide dataset manifests."
        )
    require_goal_definition(cfg)
    set_seed(cfg["project"]["seed"])
    if cfg.get("goal_data", {}).get("module1_inference_seed") is not None:
        set_seed(cfg["goal_data"]["module1_inference_seed"])

    module1_cfg_from_file = load_yaml(cfg["module1"]["config_path"])
    checkpoint_path = resolve_module1_checkpoint_path(cfg)

    device = cfg["train"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Use CPU instead.")
        device = "cpu"

    module1_cfg = module1_cfg_from_file
    checkpoint_preview = torch.load(checkpoint_path, map_location=device, weights_only=False)
    validate_module1_checkpoint_matches_config(checkpoint_preview, module1_cfg, checkpoint_path)
    condition_encoder, diffusion = build_module1_models(module1_cfg, device)
    checkpoint = load_module1_checkpoint(checkpoint_path, condition_encoder, diffusion, device)
    normalization = checkpoint["normalization"]

    for split in ["train", "val", "test"]:
        clear_cached_split(cfg["goal_data"]["cache_root"], split)
        demonstrations = adapter.load_demonstrations(split)
        dataset = GoalWindowDataset(
            demonstrations,
            hist_len=cfg["window_sampling"]["history_steps"],
            stride_steps=cfg["window_sampling"]["stride_steps"],
            min_time_after_motion_start=cfg["window_sampling"]["min_time_after_motion_start"],
            max_progress=cfg["window_sampling"]["max_progress"],
        )
        build_split_cache(
            split,
            dataset,
            condition_encoder,
            diffusion,
            normalization,
            cfg,
            module1_cfg,
            device,
            max_samples=max_samples_per_split,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/goal_inference.yaml")
    parser.add_argument(
        "--max-samples-per-split",
        type=int,
        default=None,
        help="Optional small-cache limit for smoke tests.",
    )
    args = parser.parse_args()
    main(args.config, max_samples_per_split=args.max_samples_per_split)
