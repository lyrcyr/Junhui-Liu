import torch


def get_scheduler_cfg(cfg):
    if "scheduler" in cfg:
        return cfg["scheduler"]

    model_cfg = cfg.get("model", {})
    return {
        "prediction_type": model_cfg.get("prediction_type", "x0"),
        "loss_type": model_cfg.get("loss_type", "x0_mse"),
        "diffusion_steps": model_cfg.get("diffusion_steps", 100),
        "beta_schedule": model_cfg.get("beta_schedule", "linear"),
        "beta_start": model_cfg.get("beta_start", 1e-4),
        "beta_end": model_cfg.get("beta_end", 2e-2),
        "cosine_s": model_cfg.get("cosine_s", 0.008),
        "max_beta": model_cfg.get("max_beta", 0.999),
        "ddim_steps": model_cfg.get("ddim_steps", 10),
        "ddim_eta": model_cfg.get("ddim_eta", 0.0),
    }


def validate_checkpoint_objective(checkpoint, expected_prediction_type="x0"):
    """Reject weights trained with a different diffusion prediction target."""
    checkpoint_scheduler = checkpoint.get("scheduler")
    if checkpoint_scheduler is None:
        checkpoint_scheduler = checkpoint.get("config", {}).get("scheduler", {})

    # Checkpoints created before the x-prediction migration used epsilon targets.
    checkpoint_prediction_type = checkpoint_scheduler.get(
        "prediction_type", "epsilon"
    )
    if checkpoint_prediction_type != expected_prediction_type:
        raise ValueError(
            "Incompatible checkpoint objective: checkpoint uses "
            f"'{checkpoint_prediction_type}'-prediction, but this project uses "
            f"'{expected_prediction_type}'-prediction. Train a new checkpoint "
            "from scratch; epsilon-prediction weights cannot be reused as x0 weights."
        )


def build_beta_schedule(scheduler_cfg):
    timesteps = int(scheduler_cfg["diffusion_steps"])
    beta_schedule = scheduler_cfg.get("beta_schedule", "linear")

    if beta_schedule == "linear":
        beta_start = float(scheduler_cfg["beta_start"])
        beta_end = float(scheduler_cfg["beta_end"])
        return torch.linspace(beta_start, beta_end, timesteps)

    if beta_schedule in {"squared_cosine", "square_cosine", "cosine"}:
        cosine_s = float(scheduler_cfg.get("cosine_s", 0.008))
        max_beta = float(scheduler_cfg.get("max_beta", 0.999))

        steps = torch.arange(timesteps + 1, dtype=torch.float32)
        t = steps / timesteps
        alpha_bars = torch.cos(((t + cosine_s) / (1.0 + cosine_s)) * torch.pi * 0.5) ** 2
        alpha_bars = alpha_bars / alpha_bars[0]

        betas = 1.0 - (alpha_bars[1:] / alpha_bars[:-1])
        return torch.clamp(betas, min=1e-8, max=max_beta)

    raise ValueError(f"Unsupported beta_schedule '{beta_schedule}'.")


def build_ddim_timesteps(total_timesteps, ddim_steps, device):
    if ddim_steps < 1 or ddim_steps > total_timesteps:
        raise ValueError(
            f"ddim_steps must be in [1, {total_timesteps}], got {ddim_steps}."
        )

    return torch.linspace(
        total_timesteps - 1,
        0,
        steps=ddim_steps,
        device=device
    ).long()
