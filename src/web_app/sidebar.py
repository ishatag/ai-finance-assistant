"""Left sidebar: what this app is, example questions, reset, and setup status."""

import streamlit as st

from src.web_app.view_models import EXAMPLE_QUESTIONS, setup_status


def render() -> None:
    with st.sidebar:
        st.header("AI Finance Assistant")
        st.write("Learn about investing, taxes, markets and planning. "
                 "Answers come from a reviewed knowledge base, live data tools and recent news, with sources shown.")
        st.caption("Education only. Not financial, tax or legal advice.")

        st.subheader("Try asking")
        for i, question in enumerate(EXAMPLE_QUESTIONS):
            if st.button(question, key=f"example_{i}"):
                st.session_state.pending_prompt = question

        if st.button("Clear conversation", key="clear_chat"):
            st.session_state.messages = []

        st.subheader("Setup")
        for item in setup_status():
            st.markdown(f"{item['label']}: " + (":green[Ready]" if item["ok"] else ":orange[Not set]"))
            if not item["ok"]:
                st.caption(item["hint"])
