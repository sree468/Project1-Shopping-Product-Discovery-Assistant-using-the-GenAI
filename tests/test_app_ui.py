"""Headless Streamlit AppTest verification for app.py."""

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_and_handles_chat():
    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "EComKart" in at.title[0].value

    at.chat_input[0].set_value("Show me electronics under $2500").run()
    assert not at.exception
    assert len(at.chat_message) >= 2
