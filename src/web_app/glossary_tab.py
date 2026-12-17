"""Glossary tab: search short definitions. No AI calls here, so it is instant and free.
The button hands a question to the Chat tab for the longer, sourced answer."""

import streamlit as st

from src.web_app.glossary_data import GROUPS, SLANG_NOTE, TERMS, filter_terms
from src.web_app.view_models import escape_dollars


def render() -> None:
    st.caption(f"{len(TERMS)} short definitions. For a longer answer with sources, press the button on a term "
               "and then open the Chat tab.")
    left, right = st.columns([2, 1])
    query = left.text_input("Search", placeholder="Try: ETF, risk, FOMO ...", key="glossary_query")
    group = right.selectbox("Topic", ["All"] + GROUPS, key="glossary_group")

    matches = filter_terms(query, group)
    if group in ("All", "Slang"):
        st.caption(SLANG_NOTE)
    if not matches:
        st.info("No terms match. Try a shorter word, or ask the Chat tab.")
        return

    for term, meaning, topic, question in matches:
        with st.container(border=True):
            name, text, ask = st.columns([2, 6, 2], vertical_alignment="center")
            tag = "  `slang`" if topic == "Slang" else ""
            name.markdown(f"**{escape_dollars(term)}**{tag}")
            text.write(escape_dollars(meaning))
            if ask.button("Ask the assistant", key=f"gloss_{term}"):
                st.session_state.pending_prompt = question
                st.toast("Question sent. Open the Chat tab to see the answer.")
                st.rerun()  # the Chat tab is drawn before this one, so run again for it to pick the question up
