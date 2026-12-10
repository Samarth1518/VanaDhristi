"""Theme loader injecting custom forest CSS into Streamlit."""

from __future__ import annotations

from pathlib import Path
import streamlit as st


def inject_theme() -> None:
    """Load app/ui/theme.css and inject it once via st.markdown."""
    css_path = Path(__file__).resolve().parent / "theme.css"
    css_text = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>\n{css_text}\n</style>", unsafe_allow_html=True)
