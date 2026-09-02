from .condition_encoder import ConditionEncoder
from .conditional_unet1d import ConditionalUnet1D
from .robot_goal_diffusion import GaussianDiffusion1D, build_beta_schedule


class RobotGoalDiffusionPolicy(__import__("torch").nn.Module):
    def __init__(self, condition_encoder, diffusion):
        super().__init__()
        self.condition_encoder = condition_encoder
        self.diffusion = diffusion

    def forward(self, condition_input, noisy_future, timestep):
        global_cond = self.condition_encoder(condition_input)
        return self.diffusion.denoiser(noisy_future, timestep, global_cond)


def build_model(cfg):
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    hist_len = int(data_cfg["hist_len"])
    tcn_feature_dim = int(model_cfg["tcn_feature_dim"])
    condition_dim = int(model_cfg.get("condition_dim", hist_len * tcn_feature_dim))
    if condition_dim != hist_len * tcn_feature_dim:
        raise ValueError(
            f"model.condition_dim must be hist_len*tcn_feature_dim={hist_len * tcn_feature_dim}"
        )
    encoder = ConditionEncoder(
        input_dim=int(model_cfg.get("input_dim", 6)),
        hist_len=hist_len,
        tcn_feature_dim=tcn_feature_dim,
        condition_dim=condition_dim,
    )
    denoiser = ConditionalUnet1D(
        input_dim=int(data_cfg.get("traj_dim", 3)),
        global_cond_dim=condition_dim,
        diffusion_step_embed_dim=int(model_cfg.get("diffusion_step_embed_dim", 128)),
        down_dims=model_cfg.get("down_dims", [128, 256, 512]),
        kernel_size=int(model_cfg.get("kernel_size", 3)),
        n_groups=int(model_cfg.get("n_groups", 8)),
        cond_predict_scale=bool(model_cfg.get("cond_predict_scale", True)),
    )
    diffusion_cfg = cfg["diffusion"]
    betas = build_beta_schedule(
        diffusion_cfg["num_train_timesteps"],
        beta_schedule=diffusion_cfg.get("beta_schedule", "squared_cosine"),
        cosine_s=float(diffusion_cfg.get("cosine_s", 0.008)),
        max_beta=float(diffusion_cfg.get("max_beta", 0.999)),
    )
    diffusion = GaussianDiffusion1D(
        denoiser=denoiser,
        betas=betas,
        prediction_type=diffusion_cfg.get("prediction_type", "x0"),
    )
    return RobotGoalDiffusionPolicy(encoder, diffusion)

