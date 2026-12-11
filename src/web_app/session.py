"""One assistant per browser session (so one visitor's portfolio never leaks into another's)."""

import logging

import streamlit as st

logger = logging.getLogger("finance.web")

START_ERROR = ("The assistant could not start. Check that OPENAI_API_KEY is set in your .env file "
               "(see Setup in the sidebar), then reload this page. The Portfolio and Market tabs still work.")


def get_assistant():
    """Returns the session's assistant, or None if it could not be built (for example, no API key)."""
    if "assistant" not in st.session_state:
        try:
            from src.workflow.assistant import build_assistant

            st.session_state.assistant = build_assistant()
        except Exception:  # noqa: BLE001  the message shown to the user never includes the exception text
            logger.exception("Could not start the assistant")
            return None
    return st.session_state.assistant
