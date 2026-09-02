from pathlib import Path
from typing import Any, Dict

import random

import numpy as np
import torch
import yaml


MODULE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = MODULE_ROOT.parent


def load_yaml(path) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = MODULE_ROOT / p
    with open(p, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(path):
    p = Path(path)
    if p.is_absolute():
        return p
    return (MODULE_ROOT / p).resolve()


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_from_cfg(cfg):
    device = cfg["training"].get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    return torch.device(device)
