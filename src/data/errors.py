"""Two kinds of failure, kept separate on purpose.

InvalidTickerError  -> the USER asked for something that does not exist. Retrying will not help.
DataSourceUnavailable -> the SERVICE is down, slow or rate-limiting us. Retrying (or a backup) may help.
"""


class MarketDataError(Exception):
    """Base class for all market data problems."""


class InvalidTickerError(MarketDataError):
    """The ticker symbol is malformed or does not exist."""


class DataSourceUnavailable(MarketDataError):
    """A data provider failed (network, timeout, rate limit, server error)."""
