"""VanaDrishti Streamlit Application: Forest-Themed Wildlife AI & Analytics."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# Ensure repository root and app directory are importable regardless of launch working directory
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for _p in (str(APP_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ui.components import (
    render_confidence_ring_card,
    render_figure_card,
    render_glass_table,
    render_kpi_card,
    render_methodology_timeline,
    render_page_banner,
    render_pipeline_steps,
    render_section_heading,
    render_sidebar_brand,
    render_sidebar_model_status,
    render_species_grid,
    render_stepper,
)
from ui.effects import render_home_hero, render_pond_ripple, render_sunset_scroll
from ui.plotly_theme import apply_forest_layout, build_forest_polar_clock
from ui.theme import inject_theme
from src.analytics import (
    build_events,
    classify_activity_pattern,
    get_timestamp,
    plot_hourly_activity,
    plot_species_camera_heatmap,
    plot_species_counts,
    relative_abundance_index,
    species_richness,
)
from src.compare import load_all_metrics, select_best_model
from src.config import load_config, resolve_project_path
from src.detect import LoadedDetector, draw_detections, load_detector
from src.gradcam import explain
from src.pipeline import analyze_image
from src.predict import UNCERTAIN_LABEL, LoadedModel, discover_default_model, load_model, predict_topk

NAV_PAGES = ["Home", "Identify", "Batch and Activity", "Model Report", "About and Ethics"]
SAMPLES_DIR = ROOT / "assets" / "samples"

st.set_page_config(
    page_title="VanaDrishti | Wildlife AI & Analytics",
    page_icon=":material/forest:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading VanaDrishti CNN model...")
def get_cached_model() -> Optional[LoadedModel]:
    """Load the best available trained model once and cache it across reruns."""
    found = discover_default_model()
    if found is None:
        return None
    try:
        return load_model(
            weights_path=found["weights_path"],
            class_names_path=found["class_names_path"],
            model_name=found["model_name"],
            img_size=found["img_size"],
            device_arg="auto",
        )
    except Exception as exc:
        st.error(f"Failed to load model weights: {exc}")
        return None


@st.cache_resource(show_spinner="Loading VanaDrishti animal detector...")
def get_cached_detector() -> Optional[LoadedDetector]:
    """Lazily load the ONNX animal detector once and cache it across reruns."""
    try:
        return load_detector()
    except Exception:
        return None


def _load_sample_credits() -> pd.DataFrame:
    """Load sample image credits from assets/samples/CREDITS.csv if available."""
    credits_path = SAMPLES_DIR / "CREDITS.csv"
    if not credits_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(credits_path)
    df = df[df["sample_file"].apply(lambda f: (SAMPLES_DIR / str(f)).exists())].reset_index(drop=True)
    return df


def _render_missing_model_notice() -> None:
    """Friendly empty-state message when no trained weights are present."""
    st.warning(
        "**Model status: not yet trained.** No trained weights were found in `models/` or `outputs/`.\n\n"
        "To enable live predictions:\n"
        "1. Train a model locally or on Kaggle using `notebooks/kaggle_train.ipynb`.\n"
        "2. Run `python -m src.compare` to copy `best.pth` and `class_names.json` into `models/`.\n"
        "3. Refresh this app."
    )


def _navigate_to(page_name: str) -> None:
    """Queue a page navigation before st.radio is instantiated on rerun."""
    st.session_state["_nav_target"] = page_name
    st.rerun()


def page_home(cfg: dict[str, Any], loaded_model: Optional[LoadedModel]) -> None:
    """Page 1: Forest hero, uniform KPI cards, uniform species grid, 4-step pipeline, and diel scroll."""
    species_names = [sp["common_name"] for sp in cfg["species"]]
    render_home_hero(species_names=species_names, effects_enabled=True)

    cta_col1, cta_col2, _ = st.columns([1.2, 1.2, 3.6])
    with cta_col1:
        if st.button("Identify an animal", use_container_width=True):
            _navigate_to("Identify")
    with cta_col2:
        if st.button("Analyze a batch", use_container_width=True):
            _navigate_to("Batch and Activity")

    outputs_dir = resolve_project_path(cfg, "outputs_dir")
    metrics_list = load_all_metrics(outputs_dir)
    best_metrics = select_best_model(metrics_list) if metrics_list else None

    test_acc_str = f"{best_metrics['test_accuracy']:.1%}" if best_metrics else "not yet trained"
    macro_f1_str = f"{best_metrics['macro_f1']:.1%}" if best_metrics else "not yet trained"
    model_str = loaded_model.model_name if loaded_model else "not yet trained"

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Target Species", len(cfg["species"]), "Indian mammals")
    with k2:
        render_kpi_card("Confidence Cutoff", f"{float(cfg.get('confidence_threshold', 0.60)):.0%}", "Expert review below")
    with k3:
        render_kpi_card("Active Model", model_str, "Loaded via timm")
    with k4:
        render_kpi_card("Test Accuracy", test_acc_str, "Held-out split")
    with k5:
        render_kpi_card("Macro F1", macro_f1_str, "Balanced across classes")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    render_section_heading("Meet the 10 Target Species")
    render_species_grid(cfg["species"])

    with st.expander("Show as table"):
        species_df = pd.DataFrame(
            [
                {
                    "#": idx + 1,
                    "Common Name": sp["common_name"],
                    "Scientific Name": sp["scientific_name"],
                    "Class Slug": sp["slug"],
                }
                for idx, sp in enumerate(cfg["species"])
            ]
        )
        st.dataframe(species_df, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    render_section_heading("How VanaDrishti Works")
    render_pipeline_steps()

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
    render_sunset_scroll(effects_enabled=True)
    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    if st.button("See activity analytics"):
        _navigate_to("Batch and Activity")


def _render_status_chip(status: str, all_outside_target: bool = False) -> None:
    """Render a clear status chip for Identify page pipeline results."""
    chip_map = {
        "empty": ("Empty frame", "#64748B", "rgba(100,116,139,0.14)"),
        "human_or_vehicle": ("Person or vehicle", "#D97706", "rgba(217,119,6,0.16)"),
        "animal": ("Animal", "#2E7D32", "rgba(46,125,50,0.16)"),
        "uncertain": ("Uncertain: needs expert review", "#B45309", "rgba(224,160,48,0.18)"),
        "outside_target": ("Animal outside the 10 target species", "#B45309", "rgba(224,160,48,0.18)"),
    }
    chip_key = "outside_target" if (all_outside_target and status == "uncertain") else status
    label, border_col, bg_col = chip_map.get(chip_key, ("Animal", "#2E7D32", "rgba(46,125,50,0.16)"))
    st.markdown(
        f'<div style="display:inline-block;padding:0.3rem 0.85rem;border-radius:999px;'
        f'border:1px solid {border_col};background:{bg_col};font-weight:700;font-size:0.86rem;'
        f'margin-bottom:0.65rem;">Status: {label}</div>',
        unsafe_allow_html=True,
    )


def _image_digest(pil_img: Image.Image) -> str:
    """Compute a fast deterministic hash for caching per-image Grad-CAM overlays."""
    h = hashlib.md5()
    h.update(f"{pil_img.size[0]}x{pil_img.size[1]}:".encode("ascii"))
    h.update(pil_img.tobytes())
    return h.hexdigest()[:16]


def _to_compact_overlay_array(cam_img: Optional[Image.Image], max_side: int = 384) -> Optional[np.ndarray]:
    """Convert a Grad-CAM PIL overlay to a compact uint8 RGB array (<= 384 px on longer side)."""
    if cam_img is None:
        return None
    w, h = cam_img.size
    longer = max(w, h)
    if longer > max_side:
        scale = max_side / float(longer)
        resized = cam_img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.BILINEAR,
        )
        return np.asarray(resized.convert("RGB"), dtype=np.uint8)
    return np.asarray(cam_img.convert("RGB"), dtype=np.uint8)


def _get_cached_gradcam(
    img_hash: str,
    box_idx: int,
    loaded_model: LoadedModel,
    crop_img: Image.Image,
    class_idx: int,
) -> Optional[Image.Image]:
    """Compute Grad-CAM lazily and cache compact uint8 overlays per (image hash, box index, class_idx)."""
    cache: dict[tuple[str, int, int], Optional[np.ndarray]] = st.session_state.setdefault("_gradcam_cache", {})
    key = (img_hash, int(box_idx), int(class_idx))
    if key in cache:
        arr = cache[key]
        return Image.fromarray(arr) if arr is not None else None
    cam_img = explain(
        loaded_model.model,
        loaded_model.model_name,
        crop_img,
        class_idx=class_idx,
        img_size=loaded_model.img_size,
    )
    arr = _to_compact_overlay_array(cam_img, max_side=384)
    if len(cache) >= 12:
        oldest_key = next(iter(cache))
        cache.pop(oldest_key, None)
    cache[key] = arr
    return Image.fromarray(arr) if arr is not None else None


def _animal_status_chip_html(animal: dict[str, Any]) -> str:
    """Return compact HTML status chip for a detected animal card."""
    if animal.get("outside_target_species"):
        return '<span class="vd-tag vd-tag-amber">Animal outside the 10 target species</span>'
    if animal.get("uncertain"):
        return '<span class="vd-tag vd-tag-amber">Uncertain: needs expert review</span>'
    return '<span class="vd-tag vd-tag-green">Confident</span>'


def page_identify(
    cfg: dict[str, Any],
    loaded_model: Optional[LoadedModel],
    cached_detector: Optional[LoadedDetector] = None,
) -> None:
    """Page 2: Two-column Identify page with pond ripple, sample buttons, detector boxes, donut ring, and Grad-CAM blend."""
    render_page_banner(
        "Single-Frame Classification & Explainability",
        "Identify Wildlife Species",
        "Upload a wildlife photo or pick a held-out test sample to inspect top-3 predictions and Grad-CAM focus.",
    )

    if loaded_model is None:
        _render_missing_model_notice()
        return

    det_cfg = cfg.get("detector", {})
    threshold = float(det_cfg.get("species_confident_threshold", cfg.get("confidence_threshold", 0.60)))
    outside_threshold = float(det_cfg.get("outside_target_threshold", 0.40))
    credits_df = _load_sample_credits()
    detector_available = cached_detector is not None

    col_left, col_right = st.columns([1.0, 1.15], gap="large")

    with col_left:
        has_upload = st.session_state.get("identify_uploader") is not None
        render_pond_ripple(effects_enabled=True, pulse_on_load=has_upload)

        use_detector = st.toggle(
            "Use animal detector",
            value=detector_available,
            disabled=not detector_available,
            key="identify_use_detector",
        )
        if not detector_available:
            st.caption("Detector unavailable, using classifier only")

        uploaded = st.file_uploader(
            "Upload a wildlife or camera-trap image (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="identify_uploader",
        )

        selected_sample_row: Optional[dict[str, Any]] = None
        if not credits_df.empty:
            render_section_heading("Or try a test-split sample")
            btn_cols = st.columns(2)
            for idx, row in credits_df.iterrows():
                with btn_cols[idx % 2]:
                    if st.button(row["common_name"], key=f"sample_btn_{row['species']}", use_container_width=True):
                        st.session_state["active_sample_file"] = row["sample_file"]

        if uploaded is not None:
            pil_img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
            st.session_state.pop("active_sample_file", None)
        elif st.session_state.get("active_sample_file"):
            s_name = st.session_state["active_sample_file"]
            s_path = SAMPLES_DIR / s_name
            if s_path.exists():
                pil_img = ImageOps.exif_transpose(Image.open(s_path)).convert("RGB")
                match = credits_df[credits_df["sample_file"] == s_name]
                if not match.empty:
                    selected_sample_row = match.iloc[0].to_dict()
            else:
                pil_img = None
        else:
            pil_img = None

        if selected_sample_row is not None:
            st.info(
                f"Sample credit: **{selected_sample_row['common_name']}** | "
                f"Creator: `{selected_sample_row['creator']}` | License: `{selected_sample_row['license']}` "
                "(no coordinates stored)"
            )

    with col_right:
        if pil_img is None:
            st.markdown(
                '<div class="vd-transparent-glass">'
                '<div class="vd-serif" style="font-size:1.25rem;">Awaiting camera-trap frame</div>'
                '<p style="font-size:0.9rem;margin-top:0.4rem;">'
                "Upload a photo on the left or click any <strong>Try a sample</strong> button to view "
                "top-3 species probabilities, uncertainty status, and Grad-CAM attribution."
                "</p></div>",
                unsafe_allow_html=True,
            )
            return

        analysis = analyze_image(
            pil_img,
            loaded_model=loaded_model,
            detector=cached_detector,
            use_detector=bool(use_detector and detector_available),
            confidence_threshold=threshold,
            outside_target_threshold=outside_threshold,
        )
        animals = analysis["animals"]
        all_outside = bool(animals) and all(a.get("outside_target_species") for a in animals)
        _render_status_chip(analysis["status"], all_outside_target=all_outside)

        if analysis["used_detector"]:
            annotated_img = (
                draw_detections(pil_img, analysis["detections"], animals)
                if analysis["detections"]
                else pil_img
            )
            st.image(
                annotated_img,
                caption=f"Detector output ({analysis['animal_count']} animal(s) detected)",
                use_container_width=True,
            )

        if analysis["status"] == "empty":
            st.info(
                "No animal, person, or vehicle was detected above the detector threshold. "
                "This frame is filtered as **Empty frame**."
            )
            return

        if analysis["status"] == "human_or_vehicle":
            st.warning(
                "Only **person** or **vehicle** detections were found. "
                "For privacy and ecological filtering, non-wildlife frames are not passed to the species classifier."
            )
            return

        if analysis["used_detector"] and animals:
            def _animal_note(a: dict[str, Any]) -> str:
                notes: list[str] = []
                if a.get("overlaps_another_animal"):
                    notes.append("overlaps another animal")
                if a.get("outside_target_species"):
                    notes.append(a["outside_target_note"])
                elif a.get("uncertain"):
                    notes.append(f"Uncertain (<{threshold:.0%})")
                return "; ".join(notes) if notes else "Confident"

            per_animal_rows = [
                {
                    "#": idx + 1,
                    "Species": a["species"],
                    "Classifier Conf": f"{a['confidence']:.1%}",
                    "Detector Conf": f"{a['detector_confidence']:.1%}" if a["detector_confidence"] is not None else "N/A",
                    "Note": _animal_note(a),
                }
                for idx, a in enumerate(animals)
            ]
            render_glass_table(pd.DataFrame(per_animal_rows))

        selected_idx = 0
        if len(animals) > 1:
            selected_idx = st.selectbox(
                "Select detected animal for details & Grad-CAM",
                options=list(range(len(animals))),
                format_func=lambda i: f"Animal #{i + 1}: {animals[i]['species']} ({animals[i]['confidence']:.1%})",
                key="identify_animal_selector",
            )

        selected_animal = animals[selected_idx]
        if selected_animal.get("outside_target_species"):
            st.warning(f"Low classifier confidence (<{outside_threshold:.0%}): **{selected_animal['outside_target_note']}**.")
        if selected_animal.get("overlaps_another_animal"):
            st.warning("This crop includes part of another animal, the label may be unreliable.")

        card_status = "Animal outside the 10 target species" if selected_animal.get("outside_target_species") else None
        render_confidence_ring_card(
            species_name=selected_animal["raw_species"],
            confidence=selected_animal["confidence"],
            is_uncertain=selected_animal["uncertain"],
            threshold=threshold,
            status_label=card_status,
        )

        bars_html = ['<div class="vd-frosted-section"><div style="font-weight:700;margin-bottom:0.65rem;">Top-3 Species Probabilities</div>']
        for pred in selected_animal["predictions"]:
            pct = pred["probability"] * 100.0
            bars_html.append(
                '<div style="margin-bottom:0.55rem;">'
                '<div style="display:flex;justify-content:space-between;font-size:0.88rem;font-weight:600;">'
                f'<span>{pred["label"]}</span><span class="vd-mono">{pct:.1f}%</span>'
                "</div>"
                '<div style="height:9px;background:#E8F1EA;border-radius:999px;overflow:hidden;margin-top:3px;">'
                f'<div style="width:{pct:.1f}%;height:100%;background:linear-gradient(90deg,#3E7C54,#7FB069);border-radius:999px;"></div>'
                "</div></div>"
            )
        bars_html.append("</div>")
        st.markdown("".join(bars_html), unsafe_allow_html=True)

    st.info("VanaDrishti only knows 10 Indian species. Other animals are detected but not named.")
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    render_section_heading("Grad-CAM Visual Explanation")
    blend_pct = st.slider("Heatmap blend opacity (%)", min_value=0, max_value=100, value=70, step=5)

    img_hash = _image_digest(pil_img)
    target_crop = selected_animal["crop_image"]
    cam_img = _get_cached_gradcam(
        img_hash=img_hash,
        box_idx=selected_idx,
        loaded_model=loaded_model,
        crop_img=target_crop,
        class_idx=selected_animal["top_class_idx"],
    )

    c_cam1, c_cam2 = st.columns(2)
    with c_cam1:
        st.image(
            target_crop,
            caption="What the camera saw" if not analysis["used_detector"] else f"Detected animal crop #{selected_idx + 1}",
            use_container_width=True,
        )
    with c_cam2:
        if cam_img is not None:
            resized_orig = ImageOps.fit(target_crop, cam_img.size, method=Image.Resampling.LANCZOS)
            blended = Image.blend(resized_orig, cam_img, alpha=blend_pct / 100.0)
            st.image(blended, caption=f"What the AI looked at ({selected_animal['raw_species']}, {blend_pct}% blend)", use_container_width=True)
        else:
            st.info("Grad-CAM overlay unavailable.")

    st.info(
        "**Legend:** Warm colors (red/yellow) = stronger influence on the prediction; cool blue = background ignored. "
        "If warm regions focus on stripes, spots, antlers, or ears rather than foliage, the prediction rests on real animal features."
    )

    if animals:
        render_section_heading("All detected animals")
        show_all_active = st.session_state.get("_show_all_gradcam_hash") == img_hash
        if not show_all_active:
            if st.button("Show heatmaps for all animals", key="show_all_animals_gradcam_btn"):
                st.session_state["_show_all_gradcam_hash"] = img_hash
                show_all_active = True

        if show_all_active:
            max_cards = 6
            shown_animals = animals[:max_cards]
            if len(animals) > max_cards:
                st.caption(f"+{len(animals) - max_cards} more, use the selector above.")

            # Compute any missing heatmaps one at a time (never in parallel)
            per_animal_cams: list[Optional[Image.Image]] = []
            for box_idx, animal in enumerate(shown_animals):
                per_animal_cams.append(
                    _get_cached_gradcam(
                        img_hash=img_hash,
                        box_idx=box_idx,
                        loaded_model=loaded_model,
                        crop_img=animal["crop_image"],
                        class_idx=animal["top_class_idx"],
                    )
                )

            for row_start in range(0, len(shown_animals), 3):
                row_items = shown_animals[row_start : row_start + 3]
                grid_cols = st.columns(len(row_items))
                for col_offset, animal in enumerate(row_items):
                    box_idx = row_start + col_offset
                    with grid_cols[col_offset]:
                        with st.container(border=True):
                            st.markdown(
                                f"**#{box_idx + 1} · {animal['species']}** (`{animal['confidence']:.1%}`)<br/>"
                                f"{_animal_status_chip_html(animal)}",
                                unsafe_allow_html=True,
                            )
                            if animal.get("overlaps_another_animal"):
                                st.caption("Warning: This crop includes part of another animal, the label may be unreliable.")
                            a_crop = animal["crop_image"]
                            a_cam = per_animal_cams[box_idx]
                            sub_c1, sub_c2 = st.columns(2)
                            with sub_c1:
                                st.image(a_crop, caption="Crop", use_container_width=True)
                            with sub_c2:
                                if a_cam is not None:
                                    a_orig = ImageOps.fit(a_crop, a_cam.size, method=Image.Resampling.LANCZOS)
                                    a_blend = Image.blend(a_orig, a_cam, alpha=blend_pct / 100.0)
                                    st.image(a_blend, caption="Grad-CAM", use_container_width=True)
                                else:
                                    st.caption("Grad-CAM unavailable")


def _analyze_batch_frame(
    rgb_img: Image.Image,
    image_name: str,
    camera_id: str,
    ts: Optional[datetime],
    ts_source: str,
    loaded_model: LoadedModel,
    cached_detector: Optional[LoadedDetector],
    threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run two-stage pipeline on one batch frame and return (summary_row, event_rows)."""
    analysis = analyze_image(
        rgb_img,
        loaded_model=loaded_model,
        detector=cached_detector,
        use_detector=cached_detector is not None,
        confidence_threshold=threshold,
    )
    status = analysis["status"]
    animal_count = int(analysis["animal_count"])
    species_counts = analysis["species_counts"]
    species_counts_str = ", ".join(f"{k}: {v}" for k, v in species_counts.items()) if species_counts else ""

    if status == "empty":
        summary = {
            "image_name": image_name,
            "camera_id": camera_id,
            "timestamp": ts,
            "timestamp_source": ts_source,
            "predicted_species": "Empty frame",
            "raw_top1_species": None,
            "confidence": 0.0,
            "uncertain": False,
            "status": status,
            "animal_count": 0,
            "species_counts": "",
        }
        return summary, []

    if status == "human_or_vehicle":
        summary = {
            "image_name": image_name,
            "camera_id": camera_id,
            "timestamp": ts,
            "timestamp_source": ts_source,
            "predicted_species": "Person or vehicle",
            "raw_top1_species": None,
            "confidence": 0.0,
            "uncertain": False,
            "status": status,
            "animal_count": 0,
            "species_counts": "",
        }
        return summary, []

    animals = analysis["animals"]
    top_animal = max(animals, key=lambda a: a["confidence"])
    summary = {
        "image_name": image_name,
        "camera_id": camera_id,
        "timestamp": ts,
        "timestamp_source": ts_source,
        "predicted_species": top_animal["species"],
        "raw_top1_species": top_animal["raw_species"],
        "confidence": round(float(top_animal["confidence"]), 4),
        "uncertain": bool(top_animal["uncertain"]),
        "status": status,
        "animal_count": animal_count,
        "species_counts": species_counts_str,
    }

    event_rows: list[dict[str, Any]] = []
    by_sp: dict[str, list[dict[str, Any]]] = {}
    for a in animals:
        by_sp.setdefault(a["species"], []).append(a)
    for sp_name, sp_list in by_sp.items():
        event_rows.append(
            {
                "camera_id": camera_id,
                "species": sp_name,
                "timestamp": ts,
                "confidence": round(float(max(x["confidence"] for x in sp_list)), 4),
                "animal_count": len(sp_list),
            }
        )
    return summary, event_rows


def page_batch_activity(
    cfg: dict[str, Any],
    loaded_model: Optional[LoadedModel],
    cached_detector: Optional[LoadedDetector] = None,
) -> None:
    """Page 3: Stepper, sample demo batch, KPI cards, and tabbed activity/RAI analytics."""
    render_page_banner(
        "Ecological Survey & Temporal Clustering",
        "Batch Identification & Activity Analytics",
        "Group consecutive detections into 30-minute independent events, classify diel guilds, and compute RAI.",
    )

    if loaded_model is None:
        _render_missing_model_notice()
        return

    if cached_detector is None:
        st.caption("Detector unavailable, using classifier only")

    threshold = float(cfg.get("confidence_threshold", 0.60))
    gap_minutes = int(cfg.get("event_gap_minutes", 30))
    windows = cfg.get("activity_windows")

    with st.sidebar:
        st.subheader("Batch Settings")
        if "batch_cam_id" not in st.session_state:
            st.session_state["batch_cam_id"] = "CAM_01"
        if "batch_date" not in st.session_state:
            st.session_state["batch_date"] = datetime(2026, 1, 1).date()
        if "batch_time" not in st.session_state:
            st.session_state["batch_time"] = datetime(2026, 1, 1, 6, 30).time()
        if "batch_use_fallback" not in st.session_state:
            st.session_state["batch_use_fallback"] = True

        with st.form("batch_settings_form"):
            cam_input = st.text_input("Camera Trap ID", value=st.session_state["batch_cam_id"])
            date_input = st.date_input("Fallback date (if EXIF missing)", value=st.session_state["batch_date"])
            time_input = st.time_input("Fallback time (if EXIF missing)", value=st.session_state["batch_time"])
            fallback_input = st.checkbox(
                "Apply fallback timestamp when EXIF & filename lack date/time",
                value=st.session_state["batch_use_fallback"],
            )
            if st.form_submit_button("Apply Batch Settings", use_container_width=True):
                st.session_state["batch_cam_id"] = cam_input.strip() or "CAM_01"
                st.session_state["batch_date"] = date_input
                st.session_state["batch_time"] = time_input
                st.session_state["batch_use_fallback"] = fallback_input
                st.success("Batch settings applied.")

    default_cam = st.session_state["batch_cam_id"]
    manual_date = st.session_state["batch_date"]
    manual_time = st.session_state["batch_time"]
    use_fallback_dt = st.session_state["batch_use_fallback"]

    files = st.file_uploader(
        "Upload multiple camera-trap images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    col_sb1, col_sb2 = st.columns([1.4, 3.0])
    with col_sb1:
        if st.button("Load sample batch (Demo)", use_container_width=True):
            st.session_state["use_demo_batch"] = True
    with col_sb2:
        if files:
            st.session_state["use_demo_batch"] = False

    using_demo = bool(st.session_state.get("use_demo_batch", False)) and not files
    active_step = 3 if (files or using_demo) else 1
    render_stepper(active_step)

    if not files and not using_demo:
        st.info(
            "Upload multiple camera-trap images above or click **Load sample batch (Demo)** to group "
            f"burst captures ({gap_minutes}-minute gap) into independent events and explore diel activity patterns."
        )
        return

    rows: list[dict[str, Any]] = []
    event_input_rows: list[dict[str, Any]] = []
    if using_demo:
        credits_df = _load_sample_credits()
        if credits_df.empty:
            st.warning("No sample images found in `assets/samples/`.")
            return
        st.info("**Demo timestamps, not real capture times** — synthetic timestamps spread across 4 days and diel hours.")
        demo_hours = [22, 6, 11, 18, 9, 17, 23, 5]
        demo_cams = ["CAM_NORTH", "CAM_NORTH", "CAM_WATERHOLE", "CAM_RIDGE", "CAM_WATERHOLE", "CAM_RIDGE", "CAM_NORTH", "CAM_RIDGE"]
        base_dt = datetime(2026, 4, 10, 0, 0, 0)
        for idx, row in credits_df.iterrows():
            s_path = SAMPLES_DIR / str(row["sample_file"])
            rgb_img = ImageOps.exif_transpose(Image.open(s_path)).convert("RGB")
            ts = base_dt + timedelta(days=idx // 2, hours=demo_hours[idx % len(demo_hours)], minutes=(idx * 7) % 50)
            summary_row, ev_rows = _analyze_batch_frame(
                rgb_img=rgb_img,
                image_name=row["sample_file"],
                camera_id=demo_cams[idx % len(demo_cams)],
                ts=ts,
                ts_source="Demo timestamp",
                loaded_model=loaded_model,
                cached_detector=cached_detector,
                threshold=threshold,
            )
            rows.append(summary_row)
            event_input_rows.extend(ev_rows)
    else:
        progress = st.progress(0.0, text="Processing batch images...")
        for idx, up_file in enumerate(files):
            raw_img = Image.open(up_file)
            ts = get_timestamp(raw_img, filename=up_file.name)
            ts_source = "EXIF/Filename"
            if ts is None and use_fallback_dt:
                ts = datetime.combine(manual_date, manual_time)
                ts_source = "Manual fallback"
            elif ts is None:
                ts_source = "Missing"

            rgb_img = ImageOps.exif_transpose(raw_img).convert("RGB")
            summary_row, ev_rows = _analyze_batch_frame(
                rgb_img=rgb_img,
                image_name=up_file.name,
                camera_id=default_cam.strip() or "CAM_01",
                ts=ts,
                ts_source=ts_source,
                loaded_model=loaded_model,
                cached_detector=cached_detector,
                threshold=threshold,
            )
            rows.append(summary_row)
            event_input_rows.extend(ev_rows)
            progress.progress((idx + 1) / len(files), text=f"Processed {idx + 1}/{len(files)} images")
        progress.empty()

    det_df = pd.DataFrame(rows)
    animal_events_input = pd.DataFrame(event_input_rows)
    events_df = build_events(animal_events_input, gap_minutes=gap_minutes)
    rai_df, cam_days = relative_abundance_index(events_df)
    confident_count = int((det_df["status"] == "animal").sum())
    empty_removed = int((det_df["status"] == "empty").sum())
    max_group_size = int(events_df["group_size"].max()) if (not events_df.empty and "group_size" in events_df.columns) else 0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Images", len(det_df), "Uploaded frames")
    with k2:
        render_kpi_card("Empty frames removed", empty_removed, "Filtered by detector")
    with k3:
        render_kpi_card("Confident Detections", confident_count, f"Uncertain: {int(det_df['uncertain'].sum())}")
    with k4:
        render_kpi_card("Independent Events", len(events_df), f"{gap_minutes}-min gap rule")
    with k5:
        render_kpi_card("Species Richness", species_richness(events_df), "Distinct taxa")
    with k6:
        render_kpi_card("Max group size", max_group_size, "Animals seen together")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    tab_res, tab_ev, tab_act, tab_rai = st.tabs(["Results table", "Events", "Activity patterns", "Abundance (RAI)"])

    with tab_res:
        render_glass_table(det_df)
        st.download_button(
            "Download Detections CSV",
            data=det_df.to_csv(index=False).encode("utf-8"),
            file_name="vanadrishti_batch_detections.csv",
            mime="text/csv",
        )

    with tab_ev:
        render_glass_table(events_df)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(apply_forest_layout(plot_species_counts(events_df)), use_container_width=True)
        with c2:
            st.plotly_chart(apply_forest_layout(plot_species_camera_heatmap(events_df)), use_container_width=True)

    with tab_act:
        if not events_df.empty:
            guild_rows = [
                {
                    "Species": sp_name,
                    "Independent Events": int(len(sp_ev)),
                    "Activity Pattern": classify_activity_pattern(sp_ev, windows=windows),
                }
                for sp_name, sp_ev in events_df.groupby("species")
            ]
            render_glass_table(pd.DataFrame(guild_rows))

        c_polar, c_bar = st.columns(2)
        with c_polar:
            st.plotly_chart(build_forest_polar_clock(events_df), use_container_width=True)
        with c_bar:
            st.plotly_chart(apply_forest_layout(plot_hourly_activity(events_df, polar=False)), use_container_width=True)

    with tab_rai:
        render_glass_table(rai_df)
        if cam_days is not None:
            st.caption(f"RAI = (Independent Events / {cam_days} camera-days) × 100")


def page_model_report(cfg: dict[str, Any]) -> None:
    """Page 4: Selected model hero card, highlighted comparison table, and tabbed artifacts."""
    render_page_banner(
        "Kaggle GPU Benchmark & Calibration",
        "Model Evaluation Report",
        "Metrics loaded directly from outputs/*/metrics.json and results/comparison.md.",
    )

    outputs_dir = resolve_project_path(cfg, "outputs_dir")
    results_dir = resolve_project_path(cfg, "results_dir")

    metrics_list = load_all_metrics(outputs_dir)
    if not metrics_list:
        st.info(
            "**Status: not yet trained.** No `outputs/*/metrics.json` files were found yet.\n\n"
            "Run training and `python -m src.compare` to populate real evaluation tables and plots."
        )
        return

    best = select_best_model(metrics_list)
    st.markdown(
        '<div class="vd-transparent-glass" style="margin-bottom:1.1rem;">'
        '<div class="vd-page-eyebrow" style="color:#E0A030;">Selected Best Model (Ranked by Test Macro F1)</div>'
        f'<div class="vd-serif" style="font-size:1.85rem;font-weight:700;">{best["model_name"]}</div>'
        '<div style="display:flex;gap:1.5rem;flex-wrap:wrap;margin-top:0.55rem;font-size:0.9rem;">'
        f'<span><strong>Test Acc:</strong> <span class="vd-mono">{best["test_accuracy"]:.2%}</span></span>'
        f'<span><strong>Macro F1:</strong> <span class="vd-mono">{best["macro_f1"]:.2%}</span></span>'
        f'<span><strong>Night-Sim Acc*:</strong> <span class="vd-mono">{best["night_sim_accuracy"]:.2%}</span></span>'
        f'<span><strong>Size:</strong> <span class="vd-mono">{best.get("model_size_mb")} MB</span></span>'
        f'<span><strong>CPU:</strong> <span class="vd-mono">{best.get("cpu_inference_ms_per_image")} ms/img</span></span>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    comp_df = pd.DataFrame(
        [
            {
                "Model": m["model_name"],
                "Params (M)": round(m.get("num_parameters", 0) / 1e6, 2),
                "Size (MB)": round(float(m.get("model_size_mb") or 0.0), 2),
                "Test Acc (%)": round(float(m.get("test_accuracy", 0.0)) * 100.0, 2),
                "Macro F1 (%)": round(float(m.get("macro_f1", 0.0)) * 100.0, 2),
                "Night-Sim Acc* (%)": round(float(m.get("night_sim_accuracy", 0.0)) * 100.0, 2),
                "CPU ms/img": round(float(m.get("cpu_inference_ms_per_image", 0.0)), 2),
            }
            for m in metrics_list
        ]
    ).sort_values(by="Macro F1 (%)", ascending=False)

    render_section_heading("Model Benchmark Comparison")
    render_glass_table(
        comp_df,
        highlight_min=("Params (M)", "Size (MB)", "CPU ms/img"),
        highlight_max=("Test Acc (%)", "Macro F1 (%)", "Night-Sim Acc* (%)"),
    )

    comparison_png = results_dir / "comparison.png"
    if comparison_png.exists():
        render_figure_card(comparison_png, "Model Comparison Chart (*Night-Sim is evaluated on synthetic InfraredSim)")

    model_names = [m["model_name"] for m in metrics_list]
    default_idx = model_names.index(best["model_name"]) if best["model_name"] in model_names else 0
    selected_name = st.selectbox("Inspect per-model artifacts", model_names, index=default_idx)
    selected_metrics = next(m for m in metrics_list if m["model_name"] == selected_name)
    model_out_dir = Path(selected_metrics["_output_dir"])

    tab_cm, tab_curves, tab_night, tab_cov, tab_rw = st.tabs(
        ["Confusion matrix", "Training curves", "Day vs simulated night", "Confidence vs coverage", "Real-world test"]
    )

    with tab_cm:
        cm_path = model_out_dir / "confusion_matrix.png"
        if cm_path.exists():
            render_figure_card(cm_path, f"{selected_name} — Held-Out Test Set Confusion Matrix")
        per_class = selected_metrics.get("per_class_f1", {})
        if per_class:
            render_glass_table(pd.DataFrame([{"Species": k, "Test F1": round(v, 4)} for k, v in per_class.items()]))

    with tab_curves:
        curves_path = model_out_dir / "training_curves.png"
        if curves_path.exists():
            render_figure_card(curves_path, f"{selected_name} — Loss, Accuracy & Macro F1 Curves")

    with tab_night:
        st.markdown(
            '<div class="vd-transparent-glass vd-transparent-amber">'
            "<strong>Simulated-Night Notice:</strong> Night-sim accuracy is <strong>SIMULATED</strong> using the "
            "<code>InfraredSim</code> augmentation (grayscale, reduced contrast, gamma shift, Gaussian sensor noise) "
            "on test images &mdash; it is <strong>not</strong> measured on genuine near-infrared camera-trap photographs."
            "</div>",
            unsafe_allow_html=True,
        )
        dn_df = pd.DataFrame(
            [
                {
                    "Model": m["model_name"],
                    "Day Test Acc": f"{m.get('test_accuracy', 0.0):.2%}",
                    "Day Macro F1": f"{m.get('macro_f1', 0.0):.2%}",
                    "Night-Sim Acc (Simulated)": f"{m.get('night_sim_accuracy', 0.0):.2%}",
                    "Night-Sim Macro F1 (Simulated)": f"{m.get('night_sim_macro_f1', 0.0):.2%}",
                }
                for m in metrics_list
            ]
        )
        render_glass_table(dn_df)

    with tab_cov:
        cov_data = selected_metrics.get("confidence_coverage", [])
        if cov_data:
            cov_df = pd.DataFrame(cov_data)
            cov_df["coverage"] = cov_df["coverage"].map(lambda v: f"{v:.1%}")
            cov_df["accuracy"] = cov_df["accuracy"].map(lambda v: f"{v:.1%}" if v is not None else "N/A")
            render_glass_table(cov_df)
            st.caption("Justifies the 0.60 confidence cutoff: low-confidence predictions are routed to human expert review.")

    with tab_rw:
        rw_json_path = results_dir / "realworld.json"
        rw_md_path = results_dir / "realworld.md"
        if not rw_json_path.exists() and not rw_md_path.exists():
            st.info("Real-world test: **not yet evaluated**. Run `python scripts/eval_realworld.py` to populate real camera-trap metrics.")
        else:
            if rw_json_path.exists():
                rw_data = json.loads(rw_json_path.read_text(encoding="utf-8"))
                ef = rw_data.get("empty_frames", {})
                nt = rw_data.get("non_target_animals", {})
                ov = rw_data.get("overlapping_target_species", {})
                leg = rw_data.get("legacy_classifier_comparison", {})
                r1, r2, r3, r4 = st.columns(4)
                with r1:
                    render_kpi_card("Images Tested", rw_data.get("total_images", 0), "LILA SWG Camera Traps")
                with r2:
                    render_kpi_card(
                        "Empty Frame Recall",
                        f"{ef.get('recall', 0.0):.1%}",
                        f"Precision: {ef.get('precision', 0.0):.1%}",
                    )
                with r3:
                    render_kpi_card(
                        "Non-Target Uncertain",
                        f"{nt.get('uncertain_rate_among_detected', 0.0):.1%}",
                        f"Legacy empty forced: {leg.get('empty_forced_into_any_species_rate', 1.0):.0%}",
                    )
                with r4:
                    render_kpi_card(
                        "Overlapping Confident Acc",
                        f"{ov.get('confident_acc', 0.0):.1%}",
                        "Sambar & Wild boar only",
                    )
            if rw_md_path.exists():
                st.markdown(rw_md_path.read_text(encoding="utf-8"))


def page_about_ethics() -> None:
    """Page 5: Transparent glass methodology timeline, 4 limitations, conservation ethics, and credits."""
    render_page_banner(
        "Transparency, Provenance & Safeguards",
        "About, Methodology & Conservation Ethics",
        "A free, India-focused wildlife identification and activity analytics pipeline.",
    )

    left, right = st.columns([1.1, 1.0], gap="large")
    with left:
        render_section_heading("Methodology Timeline")
        render_methodology_timeline()

    with right:
        render_section_heading("Known Limitations")
        st.markdown(
            '<div class="vd-transparent-glass vd-transparent-amber">'
            "<ol style='margin:0;padding-left:1.25rem;'>"
            "<li><strong>Domain Gap &amp; Real Camera-Trap Test:</strong> An ONNX MegaDetector stage (<code>MDV6-yolov10n</code>) now filters empty frames and crops animals before classification, but our real-world test sample (359 images from SWG Camera Traps in Vietnam/Laos) is small and mostly non-Indian species (only Sambar and Wild boar overlap directly).</li>"
            "<li><strong>Simulated Night Performance:</strong> Night-time scores are measured on <em>simulated</em> infrared images (InfraredSim), not genuine monochrome near-infrared camera-trap captures.</li>"
            "<li><strong>Group Split by Observation, Not Site:</strong> Grouping by occurrence_key prevents same-encounter leakage, but does not guarantee strict geographic/camera-station separation unless field camera IDs are available.</li>"
            "<li><strong>Scope:</strong> VanaDrishti is a free, India-focused species identification and analytics pipeline &mdash; it is an educational/research prototype, not a replacement for large-scale production platforms like MegaDetector or Wildlife Insights.</li>"
            "</ol></div>",
            unsafe_allow_html=True,
        )

        render_section_heading("Conservation Ethics")
        st.markdown(
            '<div class="vd-transparent-glass vd-transparent-crimson">'
            "<strong>Zero Geolocation Policy:</strong> Exact locations (decimalLatitude / decimalLongitude) of endangered species "
            "are <strong>never</strong> downloaded, stored in metadata.csv, or displayed in this app. Protecting precise locations "
            "of Tigers (<em>Panthera tigris</em>), Leopards (<em>Panthera pardus</em>), and Dholes (<em>Cuon alpinus</em>) prevents poaching "
            "and wildlife disturbance."
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="vd-transparent-glass">'
        '<h3 style="margin-top:0;">Acknowledgements &amp; Open-Source Licences</h3>'
        '<ul style="margin-bottom:0;">'
        '<li><strong>Biodiversity Data:</strong> <a href="https://www.gbif.org/">GBIF</a> and '
        '<a href="https://www.inaturalist.org/">iNaturalist</a> community observers sharing open-licensed '
        "(CC0, CC-BY, CC-BY-NC) Indian wildlife records.</li>"
        "<li><strong>Core Libraries:</strong> PyTorch, timm, pytorch-grad-cam, Albumentations, Plotly, and Streamlit.</li>"
        "</ul></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    cfg = load_config()
    loaded_model = get_cached_model()
    cached_detector = get_cached_detector()

    if "_nav_target" in st.session_state:
        target = st.session_state.pop("_nav_target")
        st.session_state["nav_page"] = target
        st.session_state["nav_radio"] = target

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home"

    with st.sidebar:
        render_sidebar_brand()
        selected = st.radio(
            "Navigation",
            NAV_PAGES,
            index=NAV_PAGES.index(st.session_state["nav_page"]),
            key="nav_radio",
        )
        if selected != st.session_state["nav_page"]:
            st.session_state["nav_page"] = selected

        st.markdown("---")
        render_sidebar_model_status(loaded_model.model_name if loaded_model else None)

    active_page = st.session_state["nav_page"]
    inject_theme(active_page)

    if active_page == "Home":
        page_home(cfg, loaded_model)
    elif active_page == "Identify":
        page_identify(cfg, loaded_model, cached_detector)
    elif active_page == "Batch and Activity":
        page_batch_activity(cfg, loaded_model, cached_detector)
    elif active_page == "Model Report":
        page_model_report(cfg)
    elif active_page == "About and Ethics":
        page_about_ethics()


if __name__ == "__main__":
    main()
