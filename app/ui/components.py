"""Reusable forest-themed Streamlit UI components for VanaDrishti."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Optional

import streamlit as st

SPECIES_META: dict[str, dict[str, str]] = {
    "tiger": {"code": "PT", "iucn": "Endangered"},
    "leopard": {"code": "PP", "iucn": "Vulnerable"},
    "asian_elephant": {"code": "EM", "iucn": "Endangered"},
    "indian_gaur": {"code": "BG", "iucn": "Vulnerable"},
    "chital": {"code": "AA", "iucn": ""},
    "sambar": {"code": "RU", "iucn": "Vulnerable"},
    "sloth_bear": {"code": "MU", "iucn": "Vulnerable"},
    "wild_boar": {"code": "SS", "iucn": ""},
    "dhole": {"code": "CA", "iucn": "Endangered"},
    "jungle_cat": {"code": "FC", "iucn": ""},
}


def _species_svg_icon() -> str:
    """Return a clean inline SVG wildlife track icon."""
    return (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#3E7C54" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="6.5" cy="8.5" r="1.4"/><circle cx="10.5" cy="5.5" r="1.4"/>'
        '<circle cx="14.5" cy="5.5" r="1.4"/><circle cx="18.5" cy="8.5" r="1.4"/>'
        '<path d="M8.5 14.5c0-2 1.8-3.5 4-3.5s4 1.5 4 3.5c0 1.8-1.2 3-2.5 3-.8 0-1.2-.3-1.5-.3s-.7.3-1.5.3c-1.3 0-2.5-1.2-2.5-3z"/>'
        "</svg>"
    )


def _load_logo_b64(filename: str) -> str:
    """Return base64 string for an image in assets/logos/, or empty string if missing."""
    logo_path = Path(__file__).resolve().parent.parent.parent / "assets" / "logos" / filename
    if not logo_path.exists():
        return ""
    return base64.b64encode(logo_path.read_bytes()).decode("ascii")


def render_sidebar_brand() -> None:
    """Render glassmorphism brand header in the forest sidebar with the green VanaDrishti logo."""
    logo_b64 = _load_logo_b64("logo_green.jpg")
    if logo_b64:
        icon_html = (
            f'<img src="data:image/jpeg;base64,{logo_b64}" alt="VanaDrishti logo" '
            'style="width:48px;height:48px;object-fit:contain;border-radius:10px;'
            'border:1px solid rgba(127,176,105,0.35);background:#021e05;flex-shrink:0;" />'
        )
    else:
        icon_html = (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#7FB069" '
            'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/><circle cx="11" cy="11" r="2.5"/></svg>'
        )

    st.markdown(
        '<div class="vd-sidebar-glass">'
        '<div style="display:flex;align-items:center;gap:0.65rem;">'
        f"{icon_html}"
        '<div>'
        '<div class="vd-sidebar-brand">VanaDrishti</div>'
        '<div class="vd-sidebar-sub">Indian Wildlife Camera-Trap AI</div>'
        "</div></div></div>",
        unsafe_allow_html=True,
    )


def render_sidebar_model_status(model_name: Optional[str]) -> None:
    """Render glassmorphism model status indicator at the bottom of the sidebar."""
    if model_name:
        badge = (
            "<span style='color:#7FB069;font-weight:600;'>● Model loaded:</span> "
            f"<span class='vd-model-pill'>{model_name}</span>"
        )
    else:
        badge = (
            "<span style='color:#E0A030;font-weight:600;'>○ Model:</span> "
            "<span class='vd-model-pill'>not yet trained</span>"
        )
    st.markdown(f'<div class="vd-sidebar-glass" style="font-size:0.84rem;">{badge}</div>', unsafe_allow_html=True)


def render_page_banner(eyebrow: str, title: str, subtitle: str = "") -> None:
    """Render a frosted dark-forest glass header banner readable over any background photo."""
    sub_html = f'<p class="vd-page-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="vd-page-banner">
            <div class="vd-page-eyebrow">{eyebrow}</div>
            <h1 class="vd-page-title">{title}</h1>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title: str) -> None:
    """Render a readable frosted pill heading directly over background wallpapers."""
    st.markdown(f'<div class="vd-section-heading">{title}</div>', unsafe_allow_html=True)


def render_kpi_card(label: str, value: str | int, sub: str = "") -> None:
    """Render a uniform-height glassmorphic KPI metric card."""
    sub_html = f'<div class="vd-kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="vd-glass-card">
            <div class="vd-kpi-label">{label}</div>
            <div class="vd-kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_species_grid(species_list: list[dict[str, Any]]) -> None:
    """Render the 10 target species in a uniform 5-column CSS grid (flat HTML so Markdown never treats lines as code)."""
    cards: list[str] = []
    for sp in species_list:
        slug = sp["slug"]
        meta = SPECIES_META.get(slug, {"code": "SP", "iucn": ""})
        tag_html = ""
        if meta["iucn"]:
            tag_cls = "vd-tag vd-tag-amber" if meta["iucn"] == "Endangered" else "vd-tag"
            tag_html = f'<span class="{tag_cls}">IUCN: {meta["iucn"]}</span>'

        card_html = (
            '<div class="vd-species-card">'
            "<div>"
            '<div style="display:flex;justify-content:space-between;align-items:center;">'
            f"{_species_svg_icon()}"
            f'<span class="vd-mono" style="font-size:0.72rem;color:#3A5243;">{meta["code"]}</span>'
            "</div>"
            f'<div class="vd-species-title">{sp["common_name"]}</div>'
            f'<div class="vd-species-sci">{sp["scientific_name"]}</div>'
            "</div>"
            f'<div class="vd-tag-slot">{tag_html}</div>'
            "</div>"
        )
        cards.append(card_html)
    st.markdown(f'<div class="vd-species-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_pipeline_steps() -> None:
    """Render the 4-step visual workflow pipeline on the Home page."""
    steps = [
        ("01 • Upload", "Drop a single photo or a camera-trap batch (with EXIF or demo timestamps)."),
        ("02 • Classify", "ConvNeXt-Tiny / ResNet / EfficientNet scores 10 Indian species with a 60% safety cutoff."),
        ("03 • Explain", "Grad-CAM highlights the exact stripes, antlers, or silhouette driving the prediction."),
        ("04 • Analyze", "Groups 30-minute bursts into independent events, diel guilds, and RAI abundance."),
    ]
    cols = st.columns(4)
    for col, (title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="vd-pipeline-step">
                    <div class="vd-step-num">{title}</div>
                    <div style="font-size:0.86rem;margin-top:0.35rem;color:#14261C;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_confidence_ring_card(
    species_name: str,
    confidence: float,
    is_uncertain: bool,
    threshold: float,
    status_label: Optional[str] = None,
) -> None:
    """Render the prediction result glass card with an inline SVG confidence donut."""
    pct = max(0.0, min(100.0, confidence * 100.0))
    radius = 34
    circumference = 2 * 3.14159 * radius
    dash_offset = circumference * (1.0 - confidence)
    ring_color = "#E0A030" if is_uncertain else "#3E7C54"
    status_cls = "vd-tag vd-tag-amber" if is_uncertain else "vd-tag vd-tag-green"
    status_text = status_label if status_label else ("Uncertain: needs expert review" if is_uncertain else "Confident")

    st.markdown(
        f"""
        <div class="vd-glass-card" style="flex-direction:row;align-items:center;justify-content:flex-start;gap:1.25rem;margin-bottom:1rem;min-height:auto;">
            <svg width="86" height="86" viewBox="0 0 86 86" role="img" aria-label="Confidence {pct:.1f}%">
                <circle cx="43" cy="43" r="{radius}" fill="none" stroke="rgba(232,241,234,0.22)" stroke-width="8" />
                <circle cx="43" cy="43" r="{radius}" fill="none" stroke="{ring_color}" stroke-width="8"
                        stroke-linecap="round"
                        stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{dash_offset:.1f}"
                        transform="rotate(-90 43 43)" />
                <text x="43" y="47" text-anchor="middle" font-family="JetBrains Mono, monospace"
                      font-size="14" font-weight="600" fill="#F6F3EA">{pct:.0f}%</text>
            </svg>
            <div>
                <div class="vd-kpi-label">Predicted Species</div>
                <div class="vd-serif" style="font-size:1.75rem;font-weight:700;line-height:1.15;">{species_name}</div>
                <div style="margin-top:0.4rem;">
                    <span class="{status_cls}">{status_text}</span>
                    <span style="font-size:0.78rem;opacity:0.85;margin-left:0.5rem;">Cutoff: {threshold:.0%}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_figure_card(img_path: Path, caption: str) -> None:
    """Wrap a white-background matplotlib PNG inside an intentional white figure card."""
    encoded = base64.b64encode(img_path.read_bytes()).decode("ascii")
    st.markdown(
        f"""
        <div class="vd-figure-card">
            <img src="data:image/png;base64,{encoded}" alt="{caption}" style="width:100%;height:auto;border-radius:10px;display:block;" />
            <div class="vd-figure-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stepper(active_step: int) -> None:
    """Render a 3-step horizontal progress indicator for Batch and Activity."""
    labels = ["1. Upload Batch", "2. Set Camera & Time", "3. Results & Analytics"]
    pills = []
    for idx, label in enumerate(labels, start=1):
        cls = "vd-step-pill active" if idx <= active_step else "vd-step-pill"
        pills.append(f'<div class="{cls}">{label}</div>')
    st.markdown(f'<div class="vd-stepper">{"".join(pills)}</div>', unsafe_allow_html=True)


def render_glass_table(
    df: Any,
    highlight_min: tuple[str, ...] = (),
    highlight_max: tuple[str, ...] = (),
) -> None:
    """Render a DataFrame as a transparent dark-glass HTML table with white text."""
    cols = list(df.columns)
    best_vals: dict[str, Any] = {}
    for c in cols:
        if c in highlight_min:
            best_vals[c] = df[c].min()
        elif c in highlight_max:
            best_vals[c] = df[c].max()

    headers = "".join(f"<th>{c}</th>" for c in cols)
    body_rows: list[str] = []
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            cls = ' class="vd-best-cell"' if (c in best_vals and val == best_vals[c]) else ""
            cells.append(f"<td{cls}>{val}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    table_html = (
        '<div class="vd-transparent-glass" style="overflow-x:auto;">'
        '<table class="vd-glass-table">'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_methodology_timeline() -> None:
    """Render methodology as a transparent dark-glass vertical timeline with white text."""
    items = [
        ("1. Data Sourcing", "Open-licensed Indian wildlife images (CC0, CC-BY, CC-BY-NC) queried via GBIF / iNaturalist Research-Grade observations."),
        ("2. Leakage Prevention", "Perceptual hash (pHash) deduplication and StratifiedGroupKFold splitting by occurrence_key so same-sighting photos never cross splits."),
        ("3. Two-Stage Training", "timm backbones (ConvNeXt-Tiny, ResNet-50, EfficientNet-B0) trained with frozen-head warmup, cosine LR, label smoothing (0.1), class weights, and InfraredSim augmentation."),
        ("4. Explainability", "Architecture-aware Grad-CAM overlays highlight the visual features driving each species prediction."),
        ("5. Ecological Safety", "Predictions below 60% confidence defer to human review; exact GPS coordinates are never stored or displayed."),
    ]
    blocks = [
        f'<div class="vd-timeline-item"><strong>{title}</strong>'
        f'<div style="font-size:0.9rem;margin-top:0.15rem;opacity:0.9;">{body}</div></div>'
        for title, body in items
    ]
    st.markdown(f'<div class="vd-transparent-glass">{"".join(blocks)}</div>', unsafe_allow_html=True)
