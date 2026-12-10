"""Unit tests verifying zero occurrence_key leakage across dataset splits."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.dataset import build_splits


def test_split_no_occurrence_leakage(tmp_path: Path) -> None:
    """Assert that no occurrence_key appears in more than one split."""
    rows = []
    species_list = ["tiger", "leopard", "chital", "sambar"]
    # Create multiple occurrences per species, with 2 images sharing each occurrence_key
    for sp in species_list:
        for occ_idx in range(12):
            occ_key = f"{sp}_occ_{occ_idx}"
            for img_idx in range(2):
                rows.append(
                    {
                        "image_path": f"data/raw/{sp}/{occ_key}_{img_idx}.jpg",
                        "species": sp,
                        "occurrence_key": occ_key,
                        "image_url": "https://example.org/img.jpg",
                        "license": "CC_BY_4_0",
                        "creator": "tester",
                        "state_province": "Karnataka",
                        "event_date": "2026-01-01",
                    }
                )

    meta_csv = tmp_path / "metadata.csv"
    splits_csv = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(meta_csv, index=False)

    splits_df = build_splits(metadata_csv=meta_csv, splits_csv=splits_csv, force_rebuild=True)

    assert set(splits_df["split"].unique()).issubset({"train", "val", "test"})
    assert len(splits_df) == len(rows)

    train_keys = set(splits_df.loc[splits_df["split"] == "train", "occurrence_key"])
    val_keys = set(splits_df.loc[splits_df["split"] == "val", "occurrence_key"])
    test_keys = set(splits_df.loc[splits_df["split"] == "test", "occurrence_key"])

    assert len(train_keys) > 0
    assert len(val_keys) > 0
    assert len(test_keys) > 0
    assert train_keys.isdisjoint(val_keys), "Leakage between train and val occurrence_keys"
    assert train_keys.isdisjoint(test_keys), "Leakage between train and test occurrence_keys"
    assert val_keys.isdisjoint(test_keys), "Leakage between val and test occurrence_keys"
