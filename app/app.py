"""VanaDrishti Streamlit Application: Forest-Themed Wildlife AI & Analytics."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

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
from src.gradcam import explain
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


def page_identify(cfg: dict[str, Any], loaded_model: Optional[LoadedModel]) -> None:
    """Page 2: Two-column Identify page with pond ripple, sample buttons, donut ring, and Grad-CAM blend."""
    render_page_banner(
        "Single-Frame Classification & Explainability",
        "Identify Wildlife Species",
        "Upload a wildlife photo or pick a held-out test sample to inspect top-3 predictions and Grad-CAM focus.",
    )

    if loaded_model is None:
        _render_missing_model_notice()
        return

    threshold = float(cfg.get("confidence_threshold", 0.60))
    credits_df = _load_sample_credits()

    col_left, col_right = st.columns([1.0, 1.15], gap="large")

    with col_left:
        has_upload = st.session_state.get("identify_uploader") is not None
        render_pond_ripple(effects_enabled=True, pulse_on_load=has_upload)

        uploaded = st.file_uploader(
            "Upload a wildlife or camera-trap image (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="identify_uploader",
        )

        selected_sample_row: Optional[dict[str, Any]] = None
        if not credits_df.empty:
            render_section_heading("Or try a test-split sample")
            btn_cols = st.columns(4)
            for idx, row in credits_df.iterrows():
                with btn_cols[idx % 4]:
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
                """
                <div class="vd-glass-card" style="min-height:auto;">
                    <div class="vd-serif" style="font-size:1.2rem;color:#0B1F17;">Awaiting camera-trap frame</div>
                    <p style="font-size:0.9rem;color:#3A5243;margin-top:0.4rem;">
                        Upload a photo on the left or click any <strong>Try a sample</strong> button to view
                        top-3 species probabilities, uncertainty status, and Grad-CAM attribution.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        result = predict_topk(pil_img, k=3, loaded_model=loaded_model, confidence_threshold=threshold)
        render_confidence_ring_card(
            species_name=result["top_label"],
            confidence=result["top_confidence"],
            is_uncertain=result["is_uncertain"],
            threshold=threshold,
        )

        bars_html = ['<div class="vd-frosted-section"><div style="font-weight:700;margin-bottom:0.65rem;">Top-3 Species Probabilities</div>']
        for pred in result["predictions"]:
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

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    render_section_heading("Grad-CAM Visual Explanation")
    blend_pct = st.slider("Heatmap blend opacity (%)", min_value=0, max_value=100, value=70, step=5)

    cam_img = explain(
        loaded_model.model,
        loaded_model.model_name,
        pil_img,
        class_idx=result["top_class_idx"],
        img_size=loaded_model.img_size,
    )

    c_cam1, c_cam2 = st.columns(2)
    with c_cam1:
        st.markdown('<div class="vd-figure-card">', unsafe_allow_html=True)
        st.image(pil_img, caption="What the camera saw", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with c_cam2:
        st.markdown('<div class="vd-figure-card">', unsafe_allow_html=True)
        if cam_img is not None:
            resized_orig = ImageOps.fit(pil_img, cam_img.size, method=Image.Resampling.LANCZOS)
            blended = Image.blend(resized_orig, cam_img, alpha=blend_pct / 100.0)
            st.image(blended, caption=f"What the AI looked at ({result['top_label']}, {blend_pct}% blend)", use_container_width=True)
        else:
            st.info("Grad-CAM overlay unavailable.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.info(
        "**Legend:** Warm colors (red/yellow) = stronger influence on the prediction; cool blue = background ignored. "
        "If warm regions focus on stripes, spots, antlers, or ears rather than foliage, the prediction rests on real animal features."
    )


def page_batch_activity(cfg: dict[str, Any], loaded_model: Optional[LoadedModel]) -> None:
    """Page 3: Stepper, sample demo batch, KPI cards, and tabbed activity/RAI analytics."""
    render_page_banner(
        "Ecological Survey & Temporal Clustering",
        "Batch Identification & Activity Analytics",
        "Group consecutive detections into 30-minute independent events, classify diel guilds, and compute RAI.",
    )

    if loaded_model is None:
        _render_missing_model_notice()
        return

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
            pred = predict_topk(rgb_img, k=1, loaded_model=loaded_model, confidence_threshold=threshold)
            assigned = UNCERTAIN_LABEL if pred["is_uncertain"] else pred["top_label"]
            ts = base_dt + timedelta(days=idx // 2, hours=demo_hours[idx % len(demo_hours)], minutes=(idx * 7) % 50)
            rows.append(
                {
                    "image_name": row["sample_file"],
                    "camera_id": demo_cams[idx % len(demo_cams)],
                    "timestamp": ts,
                    "timestamp_source": "Demo timestamp",
                    "predicted_species": assigned,
                    "raw_top1_species": pred["top_label"],
                    "confidence": round(pred["top_confidence"], 4),
                    "uncertain": pred["is_uncertain"],
                }
            )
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
            pred = predict_topk(rgb_img, k=1, loaded_model=loaded_model, confidence_threshold=threshold)
            assigned = UNCERTAIN_LABEL if pred["is_uncertain"] else pred["top_label"]
            rows.append(
                {
                    "image_name": up_file.name,
                    "camera_id": default_cam.strip() or "CAM_01",
                    "timestamp": ts,
                    "timestamp_source": ts_source,
                    "predicted_species": assigned,
                    "raw_top1_species": pred["top_label"],
                    "confidence": round(pred["top_confidence"], 4),
                    "uncertain": pred["is_uncertain"],
                }
            )
            progress.progress((idx + 1) / len(files), text=f"Processed {idx + 1}/{len(files)} images")
        progress.empty()

    det_df = pd.DataFrame(rows)
    events_df = build_events(det_df.rename(columns={"predicted_species": "species"}), gap_minutes=gap_minutes)
    rai_df, cam_days = relative_abundance_index(events_df)
    confident_count = int((~det_df["uncertain"]).sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Images", len(det_df), "Uploaded frames")
    with k2:
        render_kpi_card("Confident Detections", confident_count, f"Uncertain: {int(det_df['uncertain'].sum())}")
    with k3:
        render_kpi_card("Independent Events", len(events_df), f"{gap_minutes}-min gap rule")
    with k4:
        render_kpi_card("Species Richness", species_richness(events_df), "Distinct taxa")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    tab_res, tab_ev, tab_act, tab_rai = st.tabs(["Results table", "Events", "Activity patterns", "Abundance (RAI)"])

    with tab_res:
        st.dataframe(det_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Detections CSV",
            data=det_df.to_csv(index=False).encode("utf-8"),
            file_name="vanadrishti_batch_detections.csv",
            mime="text/csv",
        )

    with tab_ev:
        st.dataframe(events_df, use_container_width=True, hide_index=True)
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
            st.dataframe(pd.DataFrame(guild_rows), use_container_width=True, hide_index=True)

        c_polar, c_bar = st.columns(2)
        with c_polar:
            st.plotly_chart(build_forest_polar_clock(events_df), use_container_width=True)
        with c_bar:
            st.plotly_chart(apply_forest_layout(plot_hourly_activity(events_df, polar=False)), use_container_width=True)

    with tab_rai:
        st.dataframe(rai_df, use_container_width=True, hide_index=True)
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

    tab_cm, tab_curves, tab_night, tab_cov = st.tabs(
        ["Confusion matrix", "Training curves", "Day vs simulated night", "Confidence vs coverage"]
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
            "<li><strong>Domain Gap (iNaturalist vs. Real Camera Traps):</strong> Community wildlife photographs are typically better lit, centered, and sharper than motion-triggered field camera-trap images (which suffer from blur, partial animals, and empty triggers).</li>"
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
        page_identify(cfg, loaded_model)
    elif active_page == "Batch and Activity":
        page_batch_activity(cfg, loaded_model)
    elif active_page == "Model Report":
        page_model_report(cfg)
    elif active_page == "About and Ethics":
        page_about_ethics()


if __name__ == "__main__":
    main()
