"""Portfolio maths: turn holdings + prices into facts (values, weights, gains, concentration).

All numbers here are computed in Python. The portfolio agent hands these facts to the LLM, which
only explains them. The thresholds below are simple TEACHING rules, not industry standards, and
the agent says so.
"""

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from src.data.errors import InvalidTickerError
from src.data.market_data import normalize_symbol

SINGLE_POSITION_PCT = 25.0  # flag any one holding above this share of the portfolio
TOP3_PCT = 60.0  # flag if the three biggest holdings together exceed this
MIN_HOLDINGS = 5  # fewer positions than this is "few holdings"


class PortfolioError(ValueError):
    """The portfolio file or rows are unusable. The message is user-friendly."""


@dataclass(frozen=True)
class Holding:
    symbol: str
    shares: float
    cost_basis_per_share: float | None = None  # what you paid per share (optional)


def parse_holdings(rows: list[dict]) -> list[Holding]:
    """Validate raw rows (from JSON/CSV/a form) into Holdings. Duplicate symbols are merged."""
    merged: dict[str, tuple[float, float | None]] = {}  # symbol -> (shares, total cost or None)
    for i, row in enumerate(rows, start=1):
        try:
            symbol = normalize_symbol(str(row.get("symbol", "")))
        except InvalidTickerError as exc:
            raise PortfolioError(f"Row {i}: {exc}") from exc
        try:
            shares = float(row.get("shares"))
        except (TypeError, ValueError):
            raise PortfolioError(f"Row {i} ({symbol}): shares must be a number.") from None
        if not math.isfinite(shares) or shares <= 0:
            raise PortfolioError(f"Row {i} ({symbol}): shares must be greater than 0.")

        raw_cost = row.get("cost_basis_per_share")
        cost = None
        if raw_cost not in (None, ""):
            try:
                cost = float(raw_cost)
            except (TypeError, ValueError):
                raise PortfolioError(f"Row {i} ({symbol}): cost basis must be a number.") from None
            if not math.isfinite(cost) or cost < 0:
                raise PortfolioError(f"Row {i} ({symbol}): cost basis cannot be negative.")

        old_shares, old_total = merged.get(symbol, (0.0, 0.0))
        new_total = None if (cost is None or old_total is None) else old_total + cost * shares
        merged[symbol] = (old_shares + shares, new_total)

    return [
        Holding(sym, shares, None if total is None else total / shares)
        for sym, (shares, total) in merged.items()
    ]


def load_portfolio(path: str | Path) -> list[Holding]:
    """Read holdings from a .json (list of objects) or .csv (symbol,shares,cost_basis_per_share)."""
    path = Path(path)
    if not path.exists():
        raise PortfolioError(f"Portfolio file not found: {path}")
    try:
        if path.suffix.lower() == ".csv":
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        else:
            rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PortfolioError(f"Could not read {path.name}: {exc}") from exc
    if not isinstance(rows, list) or not rows:
        raise PortfolioError("The portfolio file must contain a non-empty list of holdings.")
    return parse_holdings(rows)


class PortfolioStore:
    """Holds the user's current holdings. The chat tool and (later) the web UI fill it; the
    portfolio agent reads it."""

    def __init__(self, holdings: list[Holding] | None = None):
        self._holdings = list(holdings or [])

    def get(self) -> list[Holding]:
        return list(self._holdings)

    def set(self, holdings: list[Holding]) -> None:
        self._holdings = list(holdings)


@dataclass
class PositionResult:
    symbol: str
    shares: float
    price: float
    value: float
    weight_pct: float
    cost_basis_per_share: float | None
    gain_loss: float | None
    gain_loss_pct: float | None


@dataclass
class PortfolioAnalysis:
    positions: list[PositionResult]
    total_value: float
    top_weight_pct: float
    top3_weight_pct: float
    effective_holdings: float  # "how many equal-sized holdings this portfolio behaves like"
    total_gain_loss: float | None  # only over positions that have a cost basis
    total_gain_loss_pct: float | None
    flags: list[str] = field(default_factory=list)
    unpriced: list[str] = field(default_factory=list)

    def to_facts_text(self) -> str:
        lines = [f"Total value of priced holdings: ${self.total_value:,.2f} across {len(self.positions)} position(s)."]
        for p in self.positions:
            line = f"- {p.symbol}: {p.shares:g} shares at ${p.price:,.2f} = ${p.value:,.2f} ({p.weight_pct:.1f}% of portfolio)"
            if p.gain_loss is not None:
                line += f"; gain/loss vs cost ${p.gain_loss:,.2f} ({p.gain_loss_pct:+.1f}%)"
            lines.append(line)
        lines.append(f"Largest holding: {self.top_weight_pct:.1f}% of the portfolio. Top 3 holdings: {self.top3_weight_pct:.1f}%.")
        lines.append(f"Effective number of holdings: {self.effective_holdings:.1f} (equal-sized positions this behaves like).")
        if self.total_gain_loss is not None:
            lines.append(f"Total gain/loss vs cost (positions with a cost basis): ${self.total_gain_loss:,.2f} ({self.total_gain_loss_pct:+.1f}%).")
        for flag in self.flags:
            lines.append(f"Note: {flag}")
        if self.unpriced:
            lines.append(f"Could not get a price for: {', '.join(self.unpriced)} (left out of the totals above).")
        lines.append(
            f"Teaching thresholds used: one holding above {SINGLE_POSITION_PCT:g}%, top 3 above {TOP3_PCT:g}%, "
            f"fewer than {MIN_HOLDINGS} holdings. These are simple rules for learning, not industry standards. "
            "Funds count as one holding each; this tool cannot see what is inside them."
        )
        return "\n".join(lines)


def analyze_portfolio(holdings: list[Holding], prices: dict[str, float]) -> PortfolioAnalysis:
    priced = [h for h in holdings if h.symbol in prices]
    unpriced = [h.symbol for h in holdings if h.symbol not in prices]
    if not priced:
        raise PortfolioError("No prices are available for any holding, so the portfolio cannot be analysed.")

    values = {h.symbol: h.shares * prices[h.symbol] for h in priced}
    total = sum(values.values())
    if total <= 0:
        raise PortfolioError("The portfolio value is zero, so weights cannot be computed.")

    positions = []
    for h in sorted(priced, key=lambda x: values[x.symbol], reverse=True):
        value = values[h.symbol]
        gain = pct = None
        if h.cost_basis_per_share is not None:
            cost = h.cost_basis_per_share * h.shares
            gain = value - cost
            pct = (gain / cost * 100) if cost else None
        positions.append(PositionResult(h.symbol, h.shares, prices[h.symbol], value, value / total * 100,
                                        h.cost_basis_per_share, gain, pct))

    weights = [p.weight_pct for p in positions]
    top, top3 = weights[0], sum(weights[:3])
    effective = 1 / sum((w / 100) ** 2 for w in weights)

    with_cost = [p for p in positions if p.gain_loss is not None]
    total_gl = total_gl_pct = None
    if with_cost:
        total_gl = sum(p.gain_loss for p in with_cost)
        total_cost = sum(p.cost_basis_per_share * p.shares for p in with_cost)
        total_gl_pct = (total_gl / total_cost * 100) if total_cost else None

    flags = []
    if top > SINGLE_POSITION_PCT:
        flags.append(f"{positions[0].symbol} is {top:.1f}% of the portfolio, above the {SINGLE_POSITION_PCT:g}% teaching threshold (concentration risk).")
    if len(positions) >= 3 and top3 > TOP3_PCT:
        flags.append(f"The top 3 holdings make up {top3:.1f}% of the portfolio, above the {TOP3_PCT:g}% teaching threshold.")
    if len(positions) < MIN_HOLDINGS:
        flags.append(f"Only {len(positions)} holding(s), fewer than the {MIN_HOLDINGS} used as a teaching minimum for diversification.")

    return PortfolioAnalysis(positions, total, top, top3, effective, total_gl, total_gl_pct, flags, unpriced)
