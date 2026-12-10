"""Phase 1 checkpoint. Run from the project root:

    python -m src.data.demo_quotes AAPL MSFT ZZZZZ

Shows: a live quote, the cache working (second AAPL is instant), and a bad ticker failing politely.
"""

import logging
import sys
import time

from src.data.market_data import safe_get_quote


def main(symbols: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    for symbol in symbols + symbols[:1]:  # ask for the first symbol twice to show the cache
        start = time.perf_counter()
        result = safe_get_quote(symbol)
        elapsed = time.perf_counter() - start
        if result["ok"]:
            q = result["quote"]
            print(
                f"{q['symbol']:<7} {q['price']:>10} {q['currency']}  "
                f"change {q['change_pct']}%  via {q['source']}  "
                f"cached={q['from_cache']}  ({elapsed:.2f}s)"
            )
        else:
            print(f"{symbol:<7} ERROR [{result['error_type']}] {result['message']}  ({elapsed:.2f}s)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["AAPL", "MSFT", "ZZZZZ"])
