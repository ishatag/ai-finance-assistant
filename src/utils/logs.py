"""Quiet the chatter from third-party libraries so real problems stand out."""

import logging

NOISY = ("yfinance", "peewee", "urllib3", "chromadb", "httpx", "httpcore", "openai")


def quiet_third_party_logs() -> None:
    """yfinance logs a scary ERROR for every unknown ticker; our code already handles that case
    and shows a friendly message, so the raw log lines only confuse."""
    for name in NOISY:
        logging.getLogger(name).setLevel(logging.CRITICAL)
