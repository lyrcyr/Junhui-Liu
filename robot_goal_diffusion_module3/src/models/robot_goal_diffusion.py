import torch
import torch.nn as nn
import torch.nn.functional as F


def build_beta_schedule(num_train_timesteps, beta_schedule="squared_cosine", cosine_s=0.008, max_beta=0.999):
    timesteps = int(num_train_timesteps)
    if beta_schedule in {"squared_cosine", "square_cosine", "cosine", "squaredcos_cap_v2"}:
        steps = torch.arange(timesteps + 1, dtype=torch.float32)
        t = steps / timesteps
        alpha_bars = torch.cos(((t + cosine_s) / (1.0 + cosine_s)) * torch.pi * 0.5) ** 2
        alpha_bars = alpha_bars / alpha_bars[0]
        betas = 1.0 - alpha_bars[1:] / alpha_bars[:-1]
        return torch.clamp(betas, min=1e-8, max=max_beta)
    if beta_schedule == "linear":
        return torch.linspace(1e-4, 2e-2, timesteps)
    raise ValueError(f"Unsupported beta_schedule: {beta_schedule}")


class GaussianDiffusion1D(nn.Module):
    def __init__(self, denoiser, betas, prediction_type="x0"):
        super().__init__()
        if prediction_type not in {"x0", "sample"}:
            raise ValueError("Module 3 only supports x0/sample clean trajectory prediction.")
        self.denoiser = denoiser
        self.prediction_type = "x0"
        betas = betas.detach().float()
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.timesteps = int(betas.shape[0])
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def q_sample(self, x0, t, noise):
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise

    def p_losses(self, target_x0, global_cond, t):
        noise = torch.randn_like(target_x0)
        noisy = self.q_sample(target_x0, t, noise)
        pred_x0 = self.denoiser(sample=noisy, timestep=t, global_cond=global_cond)
        loss = F.mse_loss(pred_x0, target_x0)
        return loss, pred_x0

    @torch.no_grad()
    def ddim_sample(self, global_cond, horizon, traj_dim, steps=1, eta=0.0):
        device = global_cond.device
        batch = global_cond.shape[0]
        x = torch.randn(batch, horizon, traj_dim, device=device)
        timesteps = torch.linspace(self.timesteps - 1, 0, steps=int(steps), device=device).long()
        for i, t_scalar in enumerate(timesteps):
            t = t_scalar.expand(batch)
            pred_x0 = self.denoiser(sample=x, timestep=t, global_cond=global_cond)
            if i == len(timesteps) - 1:
                x = pred_x0
                continue
            next_t = timesteps[i + 1].expand(batch)
            alpha_bar = self.alpha_bars[t].view(-1, 1, 1)
            alpha_bar_next = self.alpha_bars[next_t].view(-1, 1, 1)
            pred_noise = (x - torch.sqrt(alpha_bar) * pred_x0) / torch.sqrt(
                1.0 - alpha_bar
            ).clamp_min(1e-12)
            sigma = (
                eta
                * torch.sqrt((1 - alpha_bar_next) / (1 - alpha_bar))
                * torch.sqrt(1 - alpha_bar / alpha_bar_next)
            )
            direction = torch.sqrt((1 - alpha_bar_next - sigma**2).clamp_min(0.0)) * pred_noise
            noise = sigma * torch.randn_like(x) if eta > 0 else 0.0
            x = torch.sqrt(alpha_bar_next) * pred_x0 + direction + noise
        return x

