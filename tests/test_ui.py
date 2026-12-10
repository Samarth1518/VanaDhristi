"""UI tests verifying all 5 Streamlit pages render cleanly with no exceptions."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "app" / "app.py")
PAGES = ["Home", "Identify", "Batch and Activity", "Model Report", "About and Ethics"]


def test_all_pages_render_without_exceptions() -> None:
    """Render every page via AppTest, asserting zero runtime exceptions."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, f"Home raised: {at.exception}"

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised: {at.exception}"
