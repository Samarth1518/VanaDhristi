"""Theme loader injecting custom forest CSS and per-page HD forest backgrounds."""

from __future__ import annotations

import base64
from pathlib import Path
import streamlit as st

UI_DIR = Path(__file__).resolve().parent
BG_DIR = UI_DIR.parent.parent / "assets" / "backgrounds"

PAGE_BACKGROUNDS: dict[str, str] = {
    "Home": "bg_home.jpg",
    "Identify": "bg_identify.jpg",
    "Batch and Activity": "bg_batch.jpg",
    "Model Report": "bg_report.jpg",
    "About and Ethics": "bg_about.jpg",
}


@st.cache_data(show_spinner=False)
def _load_bg_base64(filename: str) -> str:
    """Read and base64-encode a local background image once per filename."""
    path = BG_DIR / filename
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def inject_theme(page_name: str = "Home") -> None:
    """Load app/ui/theme.css and apply the active page's forest wallpaper."""
    css_text = (UI_DIR / "theme.css").read_text(encoding="utf-8")

    bg_file = PAGE_BACKGROUNDS.get(page_name, "bg_home.jpg")
    bg_b64 = _load_bg_base64(bg_file)
    bg_css = ""
    if bg_b64:
        if page_name == "About and Ethics":
            scrim = "linear-gradient(180deg, rgba(7, 20, 14, 0.42) 0%, rgba(11, 31, 23, 0.56) 100%)"
        else:
            scrim = "linear-gradient(180deg, rgba(7, 20, 14, 0.34) 0%, rgba(7, 20, 14, 0.48) 100%)"
        bg_css = f"""
.stApp {{
  background-image:
    {scrim},
    url("data:image/jpeg;base64,{bg_b64}") !important;
  background-size: cover !important;
  background-position: center center !important;
  background-attachment: fixed !important;
  background-repeat: no-repeat !important;
}}
"""

    page_override_css = ""
    if page_name in ("Identify", "Batch and Activity"):
        page_override_css = """
[data-testid="stFileUploader"] > label {
  background: rgba(7, 20, 14, 0.48) !important;
  color: #F6F3EA !important;
  border: 1px solid rgba(246, 243, 234, 0.25) !important;
  backdrop-filter: blur(8px);
}
[data-testid="stFileUploaderDropzone"] {
  background: rgba(7, 20, 14, 0.38) !important;
  backdrop-filter: blur(10px) saturate(125%);
  -webkit-backdrop-filter: blur(10px) saturate(125%);
  border: 2px dashed rgba(127, 176, 105, 0.65) !important;
  color: #F6F3EA !important;
}
[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span {
  color: #F6F3EA !important;
}
[data-testid="stFileUploaderDropzone"] button {
  background: rgba(62, 124, 84, 0.85) !important;
  color: #FFFFFF !important;
  border: 1px solid rgba(246, 243, 234, 0.3) !important;
}
.vd-glass-card,
.vd-frosted-section,
.vd-figure-card {
  background: rgba(7, 20, 14, 0.40) !important;
  backdrop-filter: blur(10px) saturate(125%) !important;
  -webkit-backdrop-filter: blur(10px) saturate(125%) !important;
  border: 1px solid rgba(246, 243, 234, 0.24) !important;
  color: #F6F3EA !important;
}
.vd-glass-card *,
.vd-frosted-section *,
.vd-figure-card *,
.vd-kpi-label,
.vd-kpi-value,
.vd-kpi-sub,
.vd-figure-caption {
  color: #F6F3EA !important;
}
.vd-step-pill {
  background: rgba(7, 20, 14, 0.42) !important;
  backdrop-filter: blur(8px);
  border: 1px solid rgba(246, 243, 234, 0.24) !important;
  color: #F6F3EA !important;
}
.vd-step-pill.active {
  background: linear-gradient(135deg, rgba(31, 77, 54, 0.85), rgba(62, 124, 84, 0.85)) !important;
  border-color: rgba(127, 176, 105, 0.65) !important;
}
div[data-testid="stAlert"],
div[data-testid="stAlert"] > div,
[data-testid="stAlertContainer"],
[role="alert"] {
  background: rgba(7, 20, 14, 0.50) !important;
  background-color: rgba(7, 20, 14, 0.50) !important;
  backdrop-filter: blur(10px) !important;
  -webkit-backdrop-filter: blur(10px) !important;
  border: 1px solid rgba(246, 243, 234, 0.24) !important;
  border-left: 4px solid #7FB069 !important;
  border-radius: 14px !important;
  color: #F6F3EA !important;
}
div[data-testid="stAlert"] *,
[data-testid="stAlertContainer"] *,
[role="alert"] * {
  color: #F6F3EA !important;
}
[data-testid="stImageCaption"],
[data-testid="stCaptionContainer"] * {
  color: rgba(246, 243, 234, 0.9) !important;
}
"""

    st.markdown(f"<style>\n{css_text}\n{bg_css}\n{page_override_css}\n</style>", unsafe_allow_html=True)
