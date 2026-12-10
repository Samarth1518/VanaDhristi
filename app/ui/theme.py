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
            scrim = "linear-gradient(180deg, rgba(11, 31, 23, 0.56) 0%, rgba(18, 48, 31, 0.70) 100%)"
        else:
            scrim = "linear-gradient(180deg, rgba(7, 20, 14, 0.36) 0%, rgba(7, 20, 14, 0.52) 100%)"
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

    st.markdown(f"<style>\n{css_text}\n{bg_css}\n</style>", unsafe_allow_html=True)
