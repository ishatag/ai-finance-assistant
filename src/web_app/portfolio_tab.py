"""Portfolio tab: enter or upload holdings, then see value, allocation, gains and concentration."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.core.portfolio import PortfolioError, load_portfolio
from src.web_app import charts, company_panel, services
from src.web_app.view_models import (HOLDING_COLUMNS, build_dashboard, holdings_from_rows, holdings_from_upload,
                                     holdings_to_rows)

SAMPLE_FILE = Path(__file__).resolve().parents[2] / "portfolio.sample.json"


def _frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=HOLDING_COLUMNS)
    frame["shares"] = pd.to_numeric(frame["shares"], errors="coerce")
    frame["cost_basis_per_share"] = pd.to_numeric(frame["cost_basis_per_share"], errors="coerce")
    return frame


def _replace_table(rows: list[dict]) -> None:
    ss = st.session_state
    ss.holdings_df = _frame(rows)
    ss.editor_version += 1  # a new key makes the editor discard old edits and show the new data
    ss.dashboard = None
    ss.dashboard_error = None


def _show_dashboard(dash) -> None:
    columns = st.columns(len(dash.metrics))
    for column, metric in zip(columns, dash.metrics):
        column.metric(metric["label"], metric["value"], metric["delta"])

    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.allocation_bars(dash.allocation))
    with right:
        if dash.gain_loss:
            st.plotly_chart(charts.gain_loss_bars(dash.gain_loss))
        else:
            st.info("Add the price you paid per share (cost basis) to see gains and losses.")

    st.dataframe(dash.table, hide_index=True, column_config={
        "Shares": st.column_config.NumberColumn(format="%g"),
        "Price": st.column_config.NumberColumn(format="dollar"),
        "Value": st.column_config.NumberColumn(format="dollar"),
        "Weight %": st.column_config.NumberColumn(format="%.1f%%"),
        "Gain/loss $": st.column_config.NumberColumn(format="dollar"),
        "Gain/loss %": st.column_config.NumberColumn(format="%.1f%%"),
    })

    st.caption("A blank (None) gain/loss means no cost basis was entered for that holding.")

    for flag in dash.flags:
        st.warning(flag)
    if dash.unpriced:
        st.info("No price found for: " + ", ".join(dash.unpriced) + ". They are left out of the totals.")
    st.caption("Concentration flags use simple teaching thresholds, not industry standards. A fund counts as one "
               "holding because this tool cannot see inside it. Prices can be delayed. "
               "For an explanation in words, ask in the Chat tab: \"Explain my portfolio\".")


def render(assistant) -> None:
    ss = st.session_state
    if "holdings_df" not in ss:
        ss.holdings_df = _frame([])
        ss.editor_version = 0
        ss.dashboard = None
        ss.dashboard_error = None

    st.caption("Enter your holdings, load the sample, or upload a CSV/JSON file with columns "
               "symbol, shares, cost_basis_per_share (optional). Nothing is saved after you close the page.")

    left, right = st.columns(2)
    with left:
        if st.button("Load sample portfolio", key="load_sample"):
            _replace_table(holdings_to_rows(load_portfolio(SAMPLE_FILE)))
    with right:
        uploaded = st.file_uploader("Upload holdings (.csv or .json)", type=["csv", "json"], key="holdings_upload")
        if uploaded is not None and ss.get("last_upload") != (uploaded.name, uploaded.size):
            ss.last_upload = (uploaded.name, uploaded.size)
            try:
                _replace_table(holdings_to_rows(holdings_from_upload(uploaded.name, uploaded.getvalue())))
            except PortfolioError as exc:
                ss.dashboard_error = str(exc)

    edited = st.data_editor(
        ss.holdings_df, num_rows="dynamic", hide_index=True, key=f"holdings_editor_{ss.editor_version}",
        column_config={
            "symbol": st.column_config.TextColumn("Symbol", help="Ticker, for example AAPL or VTI"),
            "shares": st.column_config.NumberColumn("Shares", min_value=0.0),
            "cost_basis_per_share": st.column_config.NumberColumn("Paid per share (optional)", min_value=0.0),
        },
    )

    if st.button("Analyze portfolio", type="primary", key="analyze"):
        try:
            holdings = holdings_from_rows(edited.to_dict("records"))
            if assistant is not None:
                assistant.portfolio_store.set(holdings)  # lets the chat's Portfolio agent see the same holdings
            with st.spinner("Fetching prices..."):
                ss.dashboard = build_dashboard(holdings, services.quote)
            ss.dashboard_error = None
        except PortfolioError as exc:
            ss.dashboard, ss.dashboard_error = None, str(exc)

    if ss.dashboard_error:
        st.error(ss.dashboard_error)
    if ss.dashboard is not None:
        _show_dashboard(ss.dashboard)
        company_panel.render([row["Symbol"] for row in ss.dashboard.table], "portfolio_company")
