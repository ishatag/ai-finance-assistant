"""A small panel that shows a company profile for a chosen symbol. Used by the Portfolio and Market tabs.

The profile is fetched only when the button is pressed and then kept in session state. Streamlit re-runs
every tab on every click, so fetching on each run would hit the network far too often.
"""

import streamlit as st

from src.web_app import services
from src.web_app.view_models import escape_dollars, profile_view


def render(symbols: list[str], key: str) -> None:
    st.subheader("Company profile")
    if not symbols:
        st.info("Add or load some holdings first, then pick one here.")
        return
    pick_col, button_col = st.columns([3, 1], vertical_alignment="bottom")
    symbol = pick_col.selectbox("Company", symbols, key=f"{key}_pick")
    if button_col.button("Show profile", key=f"{key}_show"):
        with st.spinner("Loading company details..."):
            st.session_state[f"{key}_result"] = (symbol, services.company(symbol))

    shown = st.session_state.get(f"{key}_result")
    if not shown:
        st.caption("Pick a company and press Show profile for its sector, size, headline numbers and listed leaders.")
        return
    view = profile_view(shown[1])
    if not view["ok"]:
        st.info(view["message"])
        return

    st.markdown(f"**{escape_dollars(view['title'])}**" + (f"  \n{escape_dollars(view['subtitle'])}" if view["subtitle"] else ""))
    if view["website"]:
        st.markdown(f"[{view['website']}]({view['website']})")
    for row_start in range(0, len(view["metrics"]), 4):
        cells = st.columns(4)
        for cell, (label, value) in zip(cells, view["metrics"][row_start:row_start + 4]):
            cell.metric(label, value)
    if view["executives"]:
        st.markdown("**Leaders listed**")
        st.dataframe(view["executives"], hide_index=True)
    else:
        st.caption("No company leaders are listed for this symbol (funds and indexes usually have none).")
    st.caption(escape_dollars(view["caption"]))
