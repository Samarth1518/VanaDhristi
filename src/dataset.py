"""Dataset splitting (group-aware, zero leakage), Albumentations transforms, and PyTorch Dataset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch.utils.data import Dataset

from src.config import get_project_root, load_config, resolve_project_path
from src.utils import ensure_dir, get_logger, load_pil_rgb, set_seed

logger = get_logger("vanadrishti.dataset")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InfraredSim(A.ImageOnlyTransform):
    """Simulate camera-trap infrared / night-vision monochrome imagery.

    Applies grayscale conversion, reduced contrast, gamma shift, Gaussian sensor
    noise, and a subtle greenish/cool monochrome tint. Deterministic when
    `fixed_seed` is provided (used for reproducible simulated-night evaluation).
    """

    def __init__(
        self,
        contrast_range: tuple[float, float] = (0.65, 0.9),
        gamma_range: tuple[float, float] = (0.85, 1.25),
        noise_std_range: tuple[float, float] = (6.0, 16.0),
        tint_strength: float = 0.08,
        fixed_seed: Optional[int] = None,
        p: float = 0.35,
    ) -> None:
        super().__init__(p=p)
        self.contrast_range = contrast_range
        self.gamma_range = gamma_range
        self.noise_std_range = noise_std_range
        self.tint_strength = tint_strength
        self.fixed_seed = fixed_seed

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        rng = np.random.default_rng(self.fixed_seed) if self.fixed_seed is not None else np.random.default_rng()

        # Convert to luminance grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

        # Gamma shift (typical of IR illumination falloff)
        gamma = float(rng.uniform(*self.gamma_range))
        gray = np.clip(gray, 1e-6, 1.0) ** gamma

        # Reduce contrast slightly around mid-tone
        contrast = float(rng.uniform(*self.contrast_range))
        gray = np.clip((gray - 0.5) * contrast + 0.5, 0.0, 1.0)

        # Replicate to 3 channels and apply subtle green/cool IR tint
        rgb = np.stack([gray, gray, gray], axis=-1) * 255.0
        rgb[..., 1] = np.clip(rgb[..., 1] * (1.0 + self.tint_strength), 0.0, 255.0)
        rgb[..., 2] = np.clip(rgb[..., 2] * (1.0 + 0.35 * self.tint_strength), 0.0, 255.0)

        # Add Gaussian sensor noise
        noise_std = float(rng.uniform(*self.noise_std_range))
        noise = rng.normal(0.0, noise_std, size=rgb.shape).astype(np.float32)
        out = np.clip(rgb + noise, 0.0, 255.0).astype(np.uint8)
        return out

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return (
            "contrast_range",
            "gamma_range",
            "noise_std_range",
            "tint_strength",
            "fixed_seed",
        )


def _make_random_resized_crop(img_size: int) -> A.BasicTransform:
    """Create RandomResizedCrop compatible with installed Albumentations version."""
    try:
        return A.RandomResizedCrop(size=(img_size, img_size), scale=(0.5, 1.0), p=1.0)
    except TypeError:
        return A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.5, 1.0), p=1.0)


def _make_coarse_dropout(img_size: int) -> A.BasicTransform:
    """Create CoarseDropout compatible with installed Albumentations version."""
    max_hole = max(16, img_size // 8)
    try:
        return A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(8, max_hole),
            hole_width_range=(8, max_hole),
            p=0.3,
        )
    except TypeError:
        return A.CoarseDropout(
            max_holes=4,
            max_height=max_hole,
            max_width=max_hole,
            min_holes=1,
            min_height=8,
            min_width=8,
            p=0.3,
        )


def _make_gauss_noise() -> A.BasicTransform:
    """Create GaussNoise compatible with installed Albumentations version."""
    try:
        return A.GaussNoise(std_range=(0.02, 0.08), p=0.3)
    except TypeError:
        return A.GaussNoise(var_limit=(10.0, 50.0), p=0.3)


def get_train_transforms(img_size: int = 224) -> A.Compose:
    """Build Albumentations training augmentation pipeline including InfraredSim."""
    return A.Compose(
        [
            _make_random_resized_crop(img_size),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05, p=0.6),
            InfraredSim(p=0.35),
            A.MotionBlur(blur_limit=(3, 7), p=0.2),
            _make_gauss_noise(),
            _make_coarse_dropout(img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_eval_transforms(img_size: int = 224, night_sim: bool = False, seed: int = 42) -> A.Compose:
    """Build deterministic evaluation transforms (standard day or simulated-night)."""
    resize_target = int(round(img_size * 256 / 224))
    steps: list[Any] = [
        A.SmallestMaxSize(max_size=resize_target),
        A.CenterCrop(height=img_size, width=img_size),
    ]
    if night_sim:
        steps.append(InfraredSim(fixed_seed=seed, p=1.0))
    steps.extend(
        [
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    return A.Compose(steps)


def build_splits(
    metadata_csv: Optional[str | Path] = None,
    splits_csv: Optional[str | Path] = None,
    config_path: Optional[str | Path] = None,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Create group-stratified train/val/test splits grouped by occurrence_key.

    Guarantees that no `occurrence_key` appears in more than one split so
    multiple photos from the same wildlife observation never leak across splits.
    """
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    meta_path = Path(metadata_csv) if metadata_csv else resolve_project_path(cfg, "metadata_csv")
    out_path = Path(splits_csv) if splits_csv else resolve_project_path(cfg, "splits_csv")

    if out_path.exists() and not force_rebuild:
        logger.info("Using existing splits file: %s", out_path)
        return pd.read_csv(out_path)

    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}. Run src.download first.")

    df = pd.read_csv(meta_path)
    if df.empty:
        raise ValueError(f"Metadata file is empty: {meta_path}")

    # Normalize occurrence_key to non-empty strings
    df["occurrence_key"] = df["occurrence_key"].fillna("").astype(str).str.strip()
    missing_mask = df["occurrence_key"] == ""
    if missing_mask.any():
        df.loc[missing_mask, "occurrence_key"] = df.loc[missing_mask, "image_path"].astype(str)

    # Order classes according to config.yaml
    configured_slugs = [s["slug"] for s in cfg["species"]]
    present_slugs = [s for s in configured_slugs if s in set(df["species"].unique())]
    extra_slugs = sorted(set(df["species"].unique()) - set(present_slugs))
    class_names = present_slugs + extra_slugs
    slug_to_idx = {slug: idx for idx, slug in enumerate(class_names)}
    df["label_idx"] = df["species"].map(slug_to_idx)

    split_cfg = cfg.get("splits", {"train": 0.8, "val": 0.1, "test": 0.1})
    train_ratio = float(split_cfg.get("train", 0.8))
    val_ratio = float(split_cfg.get("val", 0.1))
    test_ratio = float(split_cfg.get("test", 0.1))

    # Perform global group-stratified split when enough groups exist, else per-group fallback
    n_groups = df["occurrence_key"].nunique()
    min_class_groups = int(df.groupby("species")["occurrence_key"].nunique().min())

    df["split"] = "train"
    if n_groups >= 10 and min_class_groups >= 5:
        # 10-fold StratifiedGroupKFold -> 8 folds train, 1 fold val, 1 fold test
        sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
        fold_assignments = np.zeros(len(df), dtype=int)
        for fold_id, (_, test_idx) in enumerate(sgkf.split(df, df["label_idx"], df["occurrence_key"])):
            fold_assignments[test_idx] = fold_id

        df.loc[fold_assignments == 0, "split"] = "val"
        df.loc[fold_assignments == 1, "split"] = "test"
        df.loc[fold_assignments >= 2, "split"] = "train"
    else:
        # Fallback for tiny test datasets: GroupShuffleSplit per species (or globally)
        val_test_frac = val_ratio + test_ratio
        gss1 = GroupShuffleSplit(n_splits=1, test_size=val_test_frac, random_state=seed)
        train_idx, temp_idx = next(gss1.split(df, df["label_idx"], df["occurrence_key"]))
        df.iloc[train_idx, df.columns.get_loc("split")] = "train"

        temp_df = df.iloc[temp_idx]
        if len(temp_df) >= 2 and temp_df["occurrence_key"].nunique() >= 2:
            rel_test = test_ratio / max(val_test_frac, 1e-6)
            gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
            val_sub, test_sub = next(gss2.split(temp_df, temp_df["label_idx"], temp_df["occurrence_key"]))
            df.iloc[temp_idx[val_sub], df.columns.get_loc("split")] = "val"
            df.iloc[temp_idx[test_sub], df.columns.get_loc("split")] = "test"
        else:
            df.iloc[temp_idx, df.columns.get_loc("split")] = "val"

    # Strict leakage verification
    train_keys = set(df.loc[df["split"] == "train", "occurrence_key"])
    val_keys = set(df.loc[df["split"] == "val", "occurrence_key"])
    test_keys = set(df.loc[df["split"] == "test", "occurrence_key"])
    if (train_keys & val_keys) or (train_keys & test_keys) or (val_keys & test_keys):
        raise AssertionError("Group split leakage detected across occurrence_key!")

    ensure_dir(out_path.parent)
    cols = ["image_path", "species", "label_idx", "occurrence_key", "split"]
    df[cols].to_csv(out_path, index=False)
    logger.info(
        "Saved splits to %s (train=%d, val=%d, test=%d)",
        out_path,
        (df["split"] == "train").sum(),
        (df["split"] == "val").sum(),
        (df["split"] == "test").sum(),
    )
    return df[cols]


def compute_class_weights(train_df: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights from the training split."""
    counts = np.bincount(train_df["label_idx"].to_numpy(dtype=int), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    total = float(counts.sum())
    weights = total / (num_classes * counts)
    # Normalize around 1.0
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class WildlifeDataset(Dataset):
    """PyTorch Dataset reading image paths and labels from splits.csv."""

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: Optional[str | Path] = None,
        transform: Optional[A.Compose] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.root_dir = Path(root_dir) if root_dir is not None else get_project_root()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        rel_path = str(row["image_path"])
        full_path = Path(rel_path) if Path(rel_path).is_absolute() else self.root_dir / rel_path
        img = load_pil_rgb(full_path)
        arr = np.array(img)
        if self.transform is not None:
            augmented = self.transform(image=arr)
            tensor = augmented["image"]
        else:
            tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float() / 255.0
        label = int(row["label_idx"])
        return tensor, label, rel_path


def print_split_summary(df: pd.DataFrame) -> None:
    """Print per-species train/val/test counts."""
    pivot = (
        df.pivot_table(index="species", columns="split", values="image_path", aggfunc="count", fill_value=0)
        .reindex(columns=["train", "val", "test"], fill_value=0)
    )
    pivot["total"] = pivot.sum(axis=1)
    print("\n=== Dataset Split Summary ===")
    print(pivot.to_string())
    print(f"\nTotal images: {len(df)} | Unique occurrence_keys: {df['occurrence_key'].nunique()}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build group-stratified train/val/test splits.")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuilding splits.csv.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = build_splits(config_path=args.config, force_rebuild=args.rebuild)
    print_split_summary(df)


if __name__ == "__main__":
    main()
