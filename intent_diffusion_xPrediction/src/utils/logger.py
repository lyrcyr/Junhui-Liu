import os
from datetime import datetime

from torch.utils.tensorboard import SummaryWriter


def create_logger(log_dir, run_name=None):
    if run_name is None:
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")

    run_dir = os.path.join(log_dir, run_name)
    return SummaryWriter(run_dir)
