"""UI tests verifying all 5 Streamlit pages render cleanly with visual effects On and Reduced."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "app" / "app.py")
PAGES = ["Home", "Identify", "Batch and Activity", "Model Report", "About and Ethics"]


def test_all_pages_effects_on_and_reduced() -> None:
    """Render every page with Visual Effects On and Reduced, asserting zero exceptions."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, f"Home (effects On) raised: {at.exception}"

    for effects_val in (True, False):
        at.sidebar.toggle[0].set_value(effects_val).run()
        assert not at.exception, f"Toggle effects={effects_val} raised: {at.exception}"

        for page_name in PAGES:
            at.sidebar.radio[0].set_value(page_name).run()
            assert not at.exception, f"Page '{page_name}' (effects={effects_val}) raised: {at.exception}"
