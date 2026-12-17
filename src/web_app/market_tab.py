"""Market overview tab: major indexes, a watchlist, and a price history chart."""

import streamlit as st

from src.data.history import VALID_PERIODS
from src.web_app import charts, company_panel, services
from src.web_app.view_models import (DEFAULT_WATCHLIST, INDEXES, build_market_rows, change_series, market_table,
                                     parse_watchlist)


def _index_tiles(rows: list[dict]) -> None:
    index_rows = rows[:len(INDEXES)]
    for column, row in zip(st.columns(len(index_rows)), index_rows):
        if row["ok"]:
            delta = None if row["change_pct"] is None else f"{row['change_pct']:+.2f}%"
            column.metric(row["name"], f"{row['price']:,.2f}", delta)
        else:
            column.metric(row["name"], "Unavailable")
            column.caption(row["message"])


def render() -> None:
    ss = st.session_state
    st.caption("Prices come from yfinance (backup: Alpha Vantage). They can be delayed and are cached for a few "
               "minutes. One day's move says little about the future.")

    watch_text = st.text_input("Watchlist (tickers separated by commas)", value=", ".join(DEFAULT_WATCHLIST), key="watchlist_text")
    watchlist = parse_watchlist(watch_text)
    refresh = st.button("Refresh prices", key="refresh_market")

    # Only fetch on first load, when the watchlist changes, or when Refresh is pressed. Other clicks
    # in the app rerun this script, and we do not want to hit the network each time.
    if refresh or ss.get("market_rows") is None or ss.get("market_key") != watchlist:
        with st.spinner("Fetching prices..."):
            ss.market_rows = build_market_rows(INDEXES + [(s, s) for s in watchlist], services.quote)
            ss.market_key = watchlist
    rows = ss.market_rows

    st.subheader("Major indexes")
    _index_tiles(rows)

    st.subheader("Watchlist")
    watch_rows = rows[len(INDEXES):]
    if watch_rows:
        st.dataframe(market_table(watch_rows), hide_index=True, column_config={
            "Price": st.column_config.NumberColumn(format="dollar"),
            "Change": st.column_config.NumberColumn(format="%+.2f"),
            "Change %": st.column_config.NumberColumn(format="%+.2f%%"),
        })
    else:
        st.info("Type at least one ticker above.")

    changes = change_series(rows)
    if changes:
        st.plotly_chart(charts.change_bars(changes))

    st.subheader("Price history")
    choices = [r["symbol"] for r in rows if r["ok"]]
    if not choices:
        st.info("Price history needs at least one working ticker.")
        return
    pick, span = st.columns(2)
    symbol = pick.selectbox("Symbol", choices, key="history_symbol")
    period = span.selectbox("Period", list(VALID_PERIODS), index=1, key="history_period")
    result = services.history(symbol, period)
    if result["ok"]:
        st.plotly_chart(charts.price_line(symbol, result["points"]))
    else:
        st.info(result["message"])

    company_panel.render([r["symbol"] for r in rows[len(INDEXES):] if r["ok"]], "market_company")
