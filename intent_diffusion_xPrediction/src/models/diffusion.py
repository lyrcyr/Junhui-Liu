import torch
import torch.nn as nn


class GaussianDiffusion1D(nn.Module):
    def __init__(
        self,
        denoiser,
        timesteps=100,
        beta_start=1e-4,
        beta_end=2e-2,
        betas=None,
        prediction_type="x0",
        loss_type="x0_mse",
    ):
        super().__init__()

        self.denoiser = denoiser
        if prediction_type not in {"x0"}:
            raise ValueError(
                f"Unsupported prediction_type '{prediction_type}'. "
                "This project uses x0-prediction."
            )
        self.prediction_type = prediction_type
        if loss_type != "x0_mse":
            raise ValueError(
                f"Unsupported loss_type '{loss_type}'. This project uses x0 MSE."
            )
        self.loss_type = loss_type

        if betas is None:
            betas = torch.linspace(beta_start, beta_end, timesteps)
        else:
            betas = betas.detach().float()

        self.timesteps = int(betas.shape[0])
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def q_sample(self, x0, t, noise):
        """
        Forward diffusion:
            x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) noise

        x0:
            [B, H, traj_dim]

        t:
            [B]

        noise:
            [B, H, traj_dim]
        """
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        x_t = torch.sqrt(alpha_bar_t) * x0 + \
            torch.sqrt(1.0 - alpha_bar_t) * noise
        return x_t

    def _build_global_cond(self, c):
        """
        Build global condition for the U-Net.

        Accepts either a prebuilt global condition [B, global_cond_dim] or a
        temporal condition [B, N, condition_dim], which is flattened while
        preserving temporal order.

        Example:
            c[:, 0, :] -> first time step features
            c[:, 1, :] -> second time step features
            ...
        final global_cond:
            [c1 ; c2 ; ... ; cN]
        """
        if c.ndim == 2:
            return c
        if c.ndim != 3:
            raise ValueError(
                f"Expected c to have shape [B, global_cond_dim] or "
                f"[B, N, condition_dim], got {c.shape}"
            )
        return c.contiguous().reshape(c.shape[0], -1)

    def p_losses(self, x0, c, t):
        """
        x0:
            ground-truth future trajectory, [B, H, traj_dim]

        c:
            condition representation, [B, N, condition_dim]

        t:
            diffusion timestep, [B]
        """
        noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0=x0, t=t, noise=noise)

        # Preserve temporal order instead of mean pooling.
        global_cond = self._build_global_cond(c)

        pred_x0 = self.denoiser(
            sample=x_noisy,
            timestep=t,
            global_cond=global_cond
        )

        if pred_x0.shape != x0.shape:
            raise RuntimeError(
                f"Denoiser output shape {pred_x0.shape} does not match "
                f"target x0 shape {x0.shape}."
            )

        # x-loss: directly regress the clean trajectory rather than the noise.
        loss = torch.mean((x0 - pred_x0) ** 2)
        return loss

    @torch.no_grad()
    def p_sample(self, x, c, t):
        """
        One reverse diffusion step.
        """
        batch_size = x.shape[0]
        device = x.device

        if isinstance(t, int):
            t_batch = torch.full(
                (batch_size,),
                t,
                device=device,
                dtype=torch.long
            )
        else:
            t_batch = t

        # Preserve temporal order instead of mean pooling.
        global_cond = self._build_global_cond(c)

        pred_x0 = self.denoiser(
            sample=x,
            timestep=t_batch,
            global_cond=global_cond
        )

        beta_t = self.betas[t_batch].view(-1, 1, 1)
        alpha_t = self.alphas[t_batch].view(-1, 1, 1)
        alpha_bar_t = self.alpha_bars[t_batch].view(-1, 1, 1)

        # Convert x0-prediction to epsilon only for the DDPM update equation.
        # clamp_min protects the final cosine-schedule step from division by 0.
        pred_noise = (
            x - torch.sqrt(alpha_bar_t) * pred_x0
        ) / torch.sqrt(1.0 - alpha_bar_t).clamp_min(1e-12)
        mean = (1.0 / torch.sqrt(alpha_t)) * (
            x - beta_t / torch.sqrt(1.0 - alpha_bar_t).clamp_min(1e-12) * pred_noise
        )

        if t_batch[0].item() == 0:
            return mean

        noise = torch.randn_like(x)
        sigma = torch.sqrt(beta_t)
        return mean + sigma * noise

    @torch.no_grad()
    def sample(self, c, horizon, traj_dim):
        """
        Generate future trajectory from Gaussian noise.

        c:
            [B, N, condition_dim]

        return:
            [B, H, traj_dim]
        """
        device = c.device
        batch_size = c.shape[0]

        x = torch.randn(
            batch_size,
            horizon,
            traj_dim,
            device=device
        )

        for t in reversed(range(self.timesteps)):
            x = self.p_sample(x=x, c=c, t=t)

        return x
