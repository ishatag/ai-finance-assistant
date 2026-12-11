"""Chat tab: a conversation with the assistant. Shows who answered, the answer, sources, disclaimer."""

import logging

import streamlit as st

from src.web_app import session
from src.web_app.view_models import (answer_to_view, error_view, escape_dollars, history_for_assistant,
                                     plain_text)

logger = logging.getLogger("finance.web")

ASK_ERROR = ("Something went wrong while answering. Please try again. If it keeps happening, "
             "check the Setup section in the sidebar.")


def _render_view(view: dict) -> None:
    if view["routed_to"]:
        st.caption("Answered by: " + ", ".join(view["routed_to"]))
    for section in view["sections"]:
        if section["label"]:
            st.markdown(f"**{section['label']}**")
        if section["status"] == "error":
            st.warning(section["text"])
        else:
            st.markdown(section["text"])
        if section["sources"]:
            count = len(section["sources"])
            with st.expander(f"Sources ({count} {'article' if count == 1 else 'articles'})"):
                st.caption("Numbers like [1] in the answer point to passages from these sources; "
                           "several passages can come from one article.")
                for src in section["sources"]:
                    title = escape_dollars(src["title"]).replace("[", "(").replace("]", ")")
                    st.markdown(f"- [{title}]({src['url']}) ({src['name']})" if src["url"] else f"- {title} ({src['name']})")
    if view["disclaimer"]:
        st.caption(view["disclaimer"])


def _show(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(escape_dollars(message["content"]))
        else:
            _render_view(message["view"])


def _ask(assistant, prompt: str, history: list[dict]) -> dict:
    try:
        return answer_to_view(assistant.ask(prompt, history))
    except Exception:  # noqa: BLE001  never show raw errors (they can contain keys or URLs)
        logger.exception("assistant.ask failed")
        return error_view(ASK_ERROR)


def render(assistant) -> None:
    ss = st.session_state
    ss.setdefault("messages", [])

    if assistant is None:
        st.error(session.START_ERROR)

    # The container comes first so the conversation draws ABOVE the input box.
    conversation = st.container()
    typed = st.chat_input("Ask about investing, taxes, markets, your goals or the news", disabled=assistant is None)
    prompt = typed or ss.pop("pending_prompt", None)

    with conversation:
        if not ss.messages and not prompt:
            st.info("Ask a question below, or pick an example from the sidebar.")
        for message in ss.messages:
            _show(message)

        if prompt and assistant is not None:
            history = history_for_assistant(ss.messages)
            user_message = {"role": "user", "content": prompt}
            ss.messages.append(user_message)
            _show(user_message)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    view = _ask(assistant, prompt, history)
                _render_view(view)
            ss.messages.append({"role": "assistant", "view": view, "plain": plain_text(view)})
