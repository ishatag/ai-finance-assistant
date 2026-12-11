"""Plotly figure builders. They only draw; all numbers arrive already prepared.

Design choices (from the data-viz guidance):
  * one hue for plain magnitude (allocation): blue
  * a blue / red pair for gains vs losses, plus a value label on every bar so colour is never the only cue
  * thin bars, light grid, no legend for a single series, transparent background so it follows the app theme
  * allocation is ranked horizontal bars (easier to compare exactly than pie slices)
"""

import plotly.graph_objects as go

BLUE = "#257de0"
RED = "#ec4647"
GRID = "rgba(128,128,128,0.25)"
AXIS = "rgba(128,128,128,0.55)"


def _style(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=15)), height=height, showlegend=False, bargap=0.5,
        margin=dict(l=10, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS)
    return fig


def allocation_bars(pairs: list[tuple[str, float]]) -> go.Figure:
    """Share of the portfolio per holding, largest on top."""
    labels = [p[0] for p in pairs]
    values = [p[1] for p in pairs]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=BLUE, text=[f"{v:.1f}%" for v in values],
        textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.1f}% of portfolio<extra></extra>",
    ))
    _style(fig, "Share of portfolio by holding", height=max(260, 60 + 42 * len(pairs)))
    fig.update_xaxes(range=[0, max(values) * 1.2 if values else 1], ticksuffix="%", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def _diverging(labels: list[str], values: list[float], title: str, text: list[str], hover: str) -> go.Figure:
    colors = [BLUE if v >= 0 else RED for v in values]
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors, text=text, textposition="outside",
                           cliponaxis=False, hovertemplate=hover))
    _style(fig, title)
    fig.add_hline(y=0, line_width=1, line_color=AXIS)
    fig.update_yaxes(zeroline=False)
    return fig


def gain_loss_bars(pairs: list[tuple[str, float]]) -> go.Figure:
    labels, values = [p[0] for p in pairs], [p[1] for p in pairs]
    text = [f"-${abs(v):,.0f}" if v < 0 else f"+${v:,.0f}" for v in values]
    return _diverging(labels, values, "Gain / loss vs cost ($)", text, "%{x}: %{y:$,.2f}<extra></extra>")


def change_bars(pairs: list[tuple[str, float]]) -> go.Figure:
    labels, values = [p[0] for p in pairs], [p[1] for p in pairs]
    text = [f"{v:+.2f}%" for v in values]
    return _diverging(labels, values, "Change since previous close (%)", text, "%{x}: %{y:+.2f}%<extra></extra>")


def price_line(symbol: str, points: list[dict]) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=[p["date"] for p in points], y=[p["close"] for p in points], mode="lines",
        line=dict(color=BLUE, width=2), hovertemplate="%{x}<br>Close: %{y:,.2f}<extra></extra>",
    ))
    _style(fig, f"{symbol} closing price", height=320)
    fig.update_xaxes(showgrid=False)
    return fig
