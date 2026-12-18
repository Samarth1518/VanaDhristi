"""Tests for Identify page polish: overlap fractions, three-way thresholds, and scalable box labels."""

from __future__ import annotations

from PIL import Image

from src.detect import compute_label_style, draw_detections
from src.pipeline import (
    OUTSIDE_TARGET_LABEL,
    _build_animal_entry,
    compute_box_overlaps,
)
from src.predict import UNCERTAIN_LABEL


def test_compute_box_overlaps_two_synthetic_boxes() -> None:
    """Verify IoU, covered fraction, and >30% overlap flagging on synthetic boxes."""
    # Box 0: [0, 0, 100, 100] (area 10,000); Box 1: [50, 0, 150, 100] (area 10,000)
    # Intersection: [50, 0, 100, 100] -> area 5,000 -> 50% covered (> 30%), IoU = 5000 / 15000 = 0.3333
    overlaps = compute_box_overlaps([[0.0, 0.0, 100.0, 100.0], [50.0, 0.0, 150.0, 100.0]])
    assert len(overlaps) == 2
    assert overlaps[0]["overlaps"] is True
    assert overlaps[1]["overlaps"] is True
    assert abs(overlaps[0]["max_covered_fraction"] - 0.5) < 1e-3
    assert abs(overlaps[0]["max_iou"] - (1.0 / 3.0)) < 1e-3

    # Disjoint boxes -> no overlap
    disjoint = compute_box_overlaps([[0.0, 0.0, 50.0, 50.0], [100.0, 100.0, 150.0, 150.0]])
    assert disjoint[0]["overlaps"] is False
    assert disjoint[1]["overlaps"] is False
    assert disjoint[0]["max_covered_fraction"] == 0.0


def test_three_way_label_thresholds_and_overlap_cap() -> None:
    """Verify >=0.60, 0.40..0.60, <0.40 labels and overlap capping without altering confidence."""
    dummy_crop = Image.new("RGB", (64, 64), (100, 100, 100))

    def _pred(conf: float, is_unc: bool) -> dict:
        return {
            "top_label": "Tiger",
            "top_confidence": conf,
            "is_uncertain": is_unc,
            "top_class_idx": 0,
            "predictions": [{"label": "Tiger", "probability": conf}],
        }

    # >= 0.60, no overlap -> species name
    high = _build_animal_entry([0, 0, 50, 50], dummy_crop, _pred(0.85, False), 0.40, 0.90, overlap_info={"max_iou": 0.0, "max_covered_fraction": 0.0, "overlaps": False})
    assert high["species"] == "Tiger"
    assert high["uncertain"] is False
    assert high["outside_target_species"] is False

    # 0.40 to < 0.60 -> Uncertain: needs expert review
    mid = _build_animal_entry([0, 0, 50, 50], dummy_crop, _pred(0.50, True), 0.40, 0.90)
    assert mid["species"] == UNCERTAIN_LABEL
    assert mid["uncertain"] is True
    assert mid["outside_target_species"] is False

    # < 0.40 -> Animal outside the 10 target species
    low = _build_animal_entry([0, 0, 50, 50], dummy_crop, _pred(0.25, True), 0.40, 0.90)
    assert low["species"] == OUTSIDE_TARGET_LABEL
    assert low["uncertain"] is True
    assert low["outside_target_species"] is True

    # >= 0.60 WITH overlap -> capped at Uncertain, numeric confidence preserved
    high_ov = _build_animal_entry([0, 0, 50, 50], dummy_crop, _pred(0.92, False), 0.40, 0.90, overlap_info={"max_iou": 0.4, "max_covered_fraction": 0.45, "overlaps": True})
    assert high_ov["species"] == UNCERTAIN_LABEL
    assert high_ov["uncertain"] is True
    assert high_ov["overlaps_another_animal"] is True
    assert high_ov["confidence"] == 0.92


def test_label_style_scales_with_image_size_and_draws_cleanly() -> None:
    """Verify font size & line width scale proportionally and draw_detections handles overlaps."""
    f_small, w_small = compute_label_style(320, 240)
    f_med, w_med = compute_label_style(1000, 800)
    f_large, w_large = compute_label_style(2400, 1800)

    assert f_small == 12
    assert 12 < f_med < 28
    assert f_large == 28
    assert w_small <= w_med <= w_large

    img = Image.new("RGB", (640, 480), (40, 60, 40))
    dets = [
        {"bbox": [20.0, 20.0, 200.0, 200.0], "category": "animal", "confidence": 0.90},
        {"bbox": [25.0, 22.0, 210.0, 210.0], "category": "animal", "confidence": 0.85},
    ]
    animals = [
        {"species": OUTSIDE_TARGET_LABEL, "confidence": 0.20, "uncertain": True, "outside_target_species": True},
        {"species": UNCERTAIN_LABEL, "confidence": 0.52, "uncertain": True, "outside_target_species": False},
    ]
    out = draw_detections(img, dets, animals)
    assert out.size == img.size
