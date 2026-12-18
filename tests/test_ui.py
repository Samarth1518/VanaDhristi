"""UI tests verifying all 5 Streamlit pages and Home CTA navigation render with zero exceptions."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "app" / "app.py")
PAGES = ["Home", "Identify", "Batch and Activity", "Model Report", "About and Ethics"]


def test_all_pages_render_without_exceptions() -> None:
    """Render every page via AppTest with detector available, asserting zero runtime exceptions."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, f"Home raised: {at.exception}"

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised: {at.exception}"


def test_all_pages_render_when_detector_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render every page cleanly when the detector fails to load (silent fallback)."""
    monkeypatch.setattr("src.detect.load_detector", lambda *args, **kwargs: None)
    st.cache_resource.clear()

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, f"Home raised with detector unavailable: {at.exception}"

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised with detector unavailable: {at.exception}"

    st.cache_resource.clear()


def test_home_cta_navigation_buttons() -> None:
    """Verify 'See activity analytics' button on Home switches cleanly to Batch and Activity."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    btn = next(b for b in at.button if b.label == "See activity analytics")
    btn.click().run()
    assert not at.exception
    assert at.sidebar.radio[0].value == "Batch and Activity"
