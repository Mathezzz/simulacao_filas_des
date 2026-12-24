from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_without_exceptions():
    app_path = Path(__file__).resolve().parents[2] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25)
    at.run()
    assert len(at.exception) == 0
