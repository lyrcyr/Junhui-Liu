import torch


def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_count = 0
    for batch in dataloader:
        condition_input = batch["condition_input"].to(device)
        target_x0 = batch["future_robot_delta"].to(device)
        global_cond = model.condition_encoder(condition_input)
        t = torch.randint(0, model.diffusion.timesteps, (target_x0.shape[0],), device=device)
        loss, _pred_x0 = model.diffusion.p_losses(target_x0, global_cond, t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * target_x0.shape[0]
        total_count += target_x0.shape[0]
    return total_loss / max(total_count, 1)


@torch.no_grad()
def validate_one_epoch(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    total_count = 0
    for batch in dataloader:
        condition_input = batch["condition_input"].to(device)
        target_x0 = batch["future_robot_delta"].to(device)
        global_cond = model.condition_encoder(condition_input)
        t = torch.randint(0, model.diffusion.timesteps, (target_x0.shape[0],), device=device)
        loss, _pred_x0 = model.diffusion.p_losses(target_x0, global_cond, t)
        total_loss += loss.item() * target_x0.shape[0]
        total_count += target_x0.shape[0]
    return total_loss / max(total_count, 1)


class Trainer:
    def __init__(self, model, optimizer, device):
        self.model = model
        self.optimizer = optimizer
        self.device = device

    def train_epoch(self, dataloader):
        return train_one_epoch(self.model, dataloader, self.optimizer, self.device)

    def validate_epoch(self, dataloader):
        return validate_one_epoch(self.model, dataloader, self.device)

