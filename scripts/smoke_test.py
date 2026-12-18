"""End-to-end smoke test for VanaDrishti: download, split, train, predict, Grad-CAM, analytics, and Streamlit app."""

from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import build_events, classify_activity_pattern, plot_hourly_activity
from src.config import load_config, resolve_project_path
from src.dataset import build_splits
from src.download import download_dataset
from src.gradcam import explain
from src.pipeline import analyze_image
from src.predict import load_model, predict_topk
from src.train import train_model
from src.utils import get_logger

logger = get_logger("vanadrishti.smoke_test")


def run_smoke_test(skip_download: bool = False, pretrained: bool = True) -> None:
    """Execute a lightweight end-to-end verification across every pipeline module."""
    cfg = load_config()
    raw_dir = resolve_project_path(cfg, "raw_dir")

    # 1. Tiny download (or reuse existing data if skip_download)
    if not skip_download:
        logger.info("Step 1/6: Running tiny dataset download (max 4 per species)...")
        counts = download_dataset(max_per_species=4)
        total_imgs = sum(counts.values())
        if total_imgs == 0:
            raise RuntimeError("Tiny download returned 0 images.")
    else:
        logger.info("Step 1/6: Reusing existing images under %s", raw_dir)

    # 2. Build splits
    logger.info("Step 2/6: Building group-stratified splits.csv...")
    splits_df = build_splits(force_rebuild=True)
    assert not splits_df.empty, "splits.csv is empty"

    # 3. 1-epoch training on a tiny subset into a temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_out = Path(tmp_dir) / "smoke_efficientnet_b0"
        logger.info("Step 3/6: Running 1-epoch smoke training (efficientnet_b0, subset=4)...")
        metrics = train_model(
            model_name="efficientnet_b0",
            epochs=1,
            batch_size=8,
            subset=4,
            device_arg="cpu",
            out_dir=str(tmp_out),
            num_workers=0,
            pretrained=pretrained,
        )
        assert (tmp_out / "best.pth").exists(), "best.pth was not saved"
        assert (tmp_out / "metrics.json").exists(), "metrics.json was not saved"
        assert "night_sim_accuracy" in metrics

        # 4. Load model, predict, and run Grad-CAM
        logger.info("Step 4/6: Testing load_model, predict_topk, and Grad-CAM...")
        loaded = load_model(
            weights_path=tmp_out / "best.pth",
            class_names_path=tmp_out / "class_names.json",
            model_name="efficientnet_b0",
            img_size=int(cfg.get("img_size", 224)),
            device_arg="cpu",
        )
        sample_rel = splits_df.iloc[0]["image_path"]
        sample_img = Image.open(ROOT / sample_rel).convert("RGB")
        pred = predict_topk(sample_img, k=3, loaded_model=loaded)
        assert len(pred["predictions"]) == min(3, len(loaded.class_names))
        cam_overlay = explain(loaded.model, loaded.model_name, sample_img, class_idx=pred["top_class_idx"])
        assert cam_overlay is not None and cam_overlay.size == (224, 224)

        blank_img = Image.new("RGB", (224, 224), (120, 120, 120))
        pipe_blank = analyze_image(blank_img, loaded_model=loaded, use_detector=True)
        assert pipe_blank["status"] in ("empty", "animal", "uncertain")

    # 5. Analytics check on synthetic timestamps
    logger.info("Step 5/6: Testing analytics event grouping and Plotly figure builders...")
    t0 = datetime(2026, 5, 1, 21, 0, 0)
    synth_df = pd.DataFrame(
        [
            {"camera_id": "CAM_1", "species": "Tiger", "timestamp": t0, "confidence": 0.9},
            {"camera_id": "CAM_1", "species": "Tiger", "timestamp": t0 + timedelta(minutes=8), "confidence": 0.85},
            {"camera_id": "CAM_1", "species": "Tiger", "timestamp": t0 + timedelta(minutes=50), "confidence": 0.92},
        ]
    )
    events = build_events(synth_df, gap_minutes=30)
    assert len(events) == 2
    assert classify_activity_pattern(events) == "Nocturnal"
    fig = plot_hourly_activity(events)
    assert fig is not None

    # 6. Headless Streamlit AppTest across all 5 sidebar pages
    logger.info("Step 6/6: Testing Streamlit app headlessly across all 5 pages...")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Home page raised exception: {at.exception}"

    for page_name in ["Identify", "Batch and Activity", "Model Report", "About and Ethics"]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"

    logger.info("ALL SMOKE TESTS PASSED SUCCESSFULLY.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VanaDrishti end-to-end smoke test.")
    parser.add_argument("--skip-download", action="store_true", help="Skip download if images already exist.")
    parser.add_argument("--no-pretrained", action="store_true", help="Use random weights in smoke test (offline mode).")
    args = parser.parse_args()
    run_smoke_test(skip_download=args.skip_download, pretrained=not args.no_pretrained)


if __name__ == "__main__":
    main()
