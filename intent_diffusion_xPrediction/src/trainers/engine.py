import torch


def train_one_epoch(
    condition_encoder,
    diffusion,
    dataloader,
    optimizer,
    device,
    writer=None,
    epoch=0,
    fusion_log_every=50,
):
    condition_encoder.train()
    diffusion.train()

    total_loss = 0.0

    for batch_idx, batch in enumerate(dataloader):
        F = batch["force_hist"].to(device)
        dF = batch["delta_force_hist"].to(device)
        Y = batch["traj_future"].to(device)

        c, diagnostics = condition_encoder(
            F,
            dF,
            return_diagnostics=True,
        )

        t = torch.randint(
            low=0,
            high=diffusion.timesteps,
            size=(Y.size(0),),
            device=device
        )

        loss = diffusion.p_losses(Y, c, t)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        global_step = epoch * len(dataloader) + batch_idx
        if writer is not None and global_step % fusion_log_every == 0:
            writer.add_scalar(
                "condition/features_abs_mean",
                diagnostics["features"].abs().mean().item(),
                global_step,
            )

        if writer is not None and batch_idx == 0:
            writer.add_histogram(
                "condition/features", diagnostics["features"][:32], global_step
            )

    return total_loss / len(dataloader)
