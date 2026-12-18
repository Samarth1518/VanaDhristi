"""Unit tests for the two-stage detector + classifier pipeline and fallback behaviour."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.analytics import build_events
from src.detect import DetectorUnavailableError, load_detector
from src.pipeline import analyze_image
from src.predict import discover_default_model, load_model

ROOT = Path(__file__).resolve().parent.parent


def _get_loaded_classifier():
    info = discover_default_model()
    assert info is not None, "Expected default model in models/"
    return load_model(
        weights_path=info["weights_path"],
        class_names_path=info["class_names_path"],
        model_name=info["model_name"],
        img_size=info["img_size"],
        device_arg="cpu",
    )


def test_blank_image_returns_empty_and_fallback_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blank frame returns status='empty' with detector, and falls back to classifier when unavailable."""
    detector = load_detector()
    assert detector is not None, "Expected ONNX detector to load"
    lm = _get_loaded_classifier()

    blank = Image.new("RGB", (320, 320), (120, 120, 120))
    res = analyze_image(blank, loaded_model=lm, detector=detector, use_detector=True)

    assert res["status"] == "empty"
    assert res["animal_count"] == 0
    assert res["animals"] == []
    assert res["used_detector"] is True

    # Simulate detector failure -> must fall back cleanly to whole-image classifier
    def _fail_detect(*args, **kwargs):
        raise DetectorUnavailableError("Simulated failure")

    monkeypatch.setattr("src.pipeline.detect_animals", _fail_detect)
    fb = analyze_image(blank, loaded_model=lm, detector=None, use_detector=True)
    assert fb["used_detector"] is False
    assert fb["status"] in ("animal", "uncertain")
    assert fb["animal_count"] == 1
    assert len(fb["animals"]) == 1
    assert fb["fallback_reason"] == "Simulated failure"


def test_pipeline_result_structure_and_human_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify stable result schema for animal and human_or_vehicle frames."""
    lm = _get_loaded_classifier()
    detector = load_detector()
    sample_path = ROOT / "assets" / "samples" / "sample_tiger.jpg"
    tiger_img = Image.open(sample_path).convert("RGB")

    res = analyze_image(tiger_img, loaded_model=lm, detector=detector, use_detector=True)
    expected_keys = {"status", "animals", "animal_count", "species_counts", "detections", "used_detector", "fallback_reason"}
    assert expected_keys.issubset(res.keys())
    assert res["status"] == "animal"
    assert res["animal_count"] >= 1
    first = res["animals"][0]
    assert {"box", "species", "raw_species", "confidence", "uncertain", "outside_target_species"}.issubset(first.keys())

    # Person-only detection must never be classified as wildlife
    monkeypatch.setattr(
        "src.pipeline.detect_animals",
        lambda *args, **kwargs: [{"bbox": [20.0, 20.0, 150.0, 200.0], "category": "person", "confidence": 0.88}],
    )
    hv_res = analyze_image(tiger_img, loaded_model=lm, detector=detector, use_detector=True)
    assert hv_res["status"] == "human_or_vehicle"
    assert hv_res["animal_count"] == 0
    assert hv_res["animals"] == []


def test_build_events_group_size() -> None:
    """build_events preserves 30-min grouping and records max animal_count as group_size."""
    t0 = datetime(2026, 6, 1, 21, 0, 0)
    df = pd.DataFrame(
        [
            {"camera_id": "CAM_1", "species": "Chital", "timestamp": t0, "confidence": 0.90, "animal_count": 2},
            {"camera_id": "CAM_1", "species": "Chital", "timestamp": t0 + timedelta(minutes=5), "confidence": 0.85, "animal_count": 4},
            {"camera_id": "CAM_1", "species": "Chital", "timestamp": t0 + timedelta(minutes=50), "confidence": 0.88, "animal_count": 1},
        ]
    )
    events = build_events(df, gap_minutes=30).sort_values("start_time").reset_index(drop=True)
    assert len(events) == 2
    assert events.loc[0, "group_size"] == 4
    assert events.loc[1, "group_size"] == 1
