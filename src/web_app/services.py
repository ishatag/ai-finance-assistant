"""The data lookups the screens use, reached through one door.

The screens call these wrappers instead of importing the data functions directly. That keeps the
screens simple and lets tests swap in fake data without touching the network.
"""


def quote(symbol: str) -> dict:
    from src.data import market_data

    return market_data.safe_get_quote(symbol)


def history(symbol: str, period: str) -> dict:
    from src.data import history as history_module

    return history_module.safe_get_history(symbol, period)


def company(symbol: str) -> dict:
    from src.data import company as company_module

    return company_module.safe_get_company_profile(symbol)
