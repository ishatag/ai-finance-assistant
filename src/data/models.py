"""The one shape of data every provider must return, so the rest of the app never cares
whether a quote came from yfinance or Alpha Vantage."""

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class Quote:
    symbol: str
    price: float
    previous_close: float | None
    currency: str
    source: str
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    from_cache: bool = False

    @property
    def change(self) -> float | None:
        if self.previous_close is None:
            return None
        return self.price - self.previous_close

    @property
    def change_pct(self) -> float | None:
        if not self.previous_close:  # None or 0
            return None
        return (self.price - self.previous_close) / self.previous_close * 100

    def to_dict(self) -> dict:
        """Plain dict, safe to hand to an LLM or a UI."""
        return {
            "symbol": self.symbol,
            "price": round(self.price, 2),
            "previous_close": None if self.previous_close is None else round(self.previous_close, 2),
            "change": None if self.change is None else round(self.change, 2),
            "change_pct": None if self.change_pct is None else round(self.change_pct, 2),
            "currency": self.currency,
            "source": self.source,
            "as_of": self.fetched_at.isoformat(timespec="seconds"),
            "from_cache": self.from_cache,
        }
