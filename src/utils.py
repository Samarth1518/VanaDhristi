"""Shared utilities: seeding, logging, device selection, and image helpers."""

from __future__ import annotations

import logging
import os
import random
import re
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageOps


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a configured logger with consistent formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def get_device(device_arg: str = "auto"):
    """Resolve compute device from an explicit name or 'auto'."""
    import torch

    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if missing and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def slugify_species(name: str) -> str:
    """Convert a species name into a lowercase underscore slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower())
    return cleaned.strip("_")


def load_pil_rgb(path: str | Path) -> Image.Image:
    """Open an image file, apply EXIF orientation, and convert to RGB."""
    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img)
        return oriented.convert("RGB")


def resize_max_side(img: Image.Image, max_side: int = 512) -> Image.Image:
    """Resize a PIL image proportionally so its longest side is at most `max_side`."""
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def count_parameters(model) -> int:
    """Count total trainable + non-trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters())


def get_file_size_mb(path: str | Path) -> Optional[float]:
    """Return file size in megabytes, or None if the file does not exist."""
    p = Path(path)
    if not p.exists():
        return None
    return round(p.stat().st_size / (1024.0 * 1024.0), 3)
