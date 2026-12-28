"""Resolve project paths and set reproducible random seeds for AnoCalib."""

import os
import random
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path):
    """Resolve relative paths against the repository root."""
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path)


def setup_seed(seed):
    """Seed the random number generators used by the experiment."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
