"""Retry with exponential backoff: wait 0.5s, then 1s, then 2s...

Why not retry instantly? A struggling server needs breathing room, and hammering it
makes rate limits worse.
"""

import time
from typing import Callable, TypeVar

T = TypeVar("T")


def call_with_retry(
    fn: Callable[[], T],
    *,
    retries: int,
    base_delay: float,
    retry_on: tuple[type[Exception], ...],
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call fn(). If it raises one of `retry_on`, wait and try again, up to `retries`
    extra times. Any other exception is raised immediately (it will not get better)."""
    attempt = 0
    while True:
        try:
            return fn()
        except retry_on:
            if attempt >= retries:
                raise
            sleep(base_delay * (2 ** attempt))
            attempt += 1
