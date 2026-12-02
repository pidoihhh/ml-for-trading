"""Smoke test: the dashboard loads and renders without errors (no browser needed)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "dashboard.py")


def test_dashboard_runs_on_synthetic_data():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Strategy Lab"
    assert len(at.dataframe) >= 1          # metrics table rendered
