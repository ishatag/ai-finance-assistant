"""Finance math in plain Python. The LLM never does arithmetic; it only explains these results.

Model used everywhere (so the numbers agree with each other):
  * the return is a constant yearly percentage, compounded MONTHLY
  * contributions are added at the END of each month
  * no taxes, fees or inflation (results are in "nominal" dollars)

Each balance step is:   balance = balance * (1 + r) + contribution      (r = yearly rate / 12)
"""

import math

MAX_YEARS = 100
MIN_RATE_PCT, MAX_RATE_PCT = -50.0, 50.0


class CalculationError(ValueError):
    """The inputs cannot be used (negative money, absurd years...). The message is user-friendly."""


def _number(value, name: str, *, minimum: float, maximum: float | None = None, strict_min: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CalculationError(f"{name} must be a number.")
    too_low = value <= minimum if strict_min else value < minimum
    if too_low:
        word = "greater than" if strict_min else "at least"
        raise CalculationError(f"{name} must be {word} {minimum:g}.")
    if maximum is not None and value > maximum:
        raise CalculationError(f"{name} must be at most {maximum:g}.")
    return float(value)


def _setup(annual_rate_pct, years) -> tuple[float, int]:
    rate = _number(annual_rate_pct, "The yearly return", minimum=MIN_RATE_PCT, maximum=MAX_RATE_PCT)
    yrs = _number(years, "The number of years", minimum=0, maximum=MAX_YEARS, strict_min=True)
    months = max(1, round(yrs * 12))
    return rate / 100 / 12, months


def future_value(principal: float, monthly_contribution: float, annual_rate_pct: float, years: float) -> float:
    """What a starting balance plus monthly savings grows to."""
    p = _number(principal, "The starting amount", minimum=0)
    c = _number(monthly_contribution, "The monthly amount", minimum=0)
    r, n = _setup(annual_rate_pct, years)
    if r == 0:
        return p + c * n
    growth = (1 + r) ** n
    return p * growth + c * (growth - 1) / r


def required_monthly_contribution(target: float, principal: float, annual_rate_pct: float, years: float) -> float:
    """The monthly saving needed to reach `target`. Returns 0 if the starting amount alone gets there."""
    t = _number(target, "The goal amount", minimum=0, strict_min=True)
    p = _number(principal, "The starting amount", minimum=0)
    r, n = _setup(annual_rate_pct, years)
    growth = (1 + r) ** n
    still_needed = t - p * growth
    if still_needed <= 0:
        return 0.0
    if r == 0:
        return still_needed / n
    return still_needed * r / (growth - 1)


def years_to_goal(target: float, principal: float, monthly_contribution: float, annual_rate_pct: float) -> float | None:
    """Years until the balance reaches `target`, or None if it would take more than MAX_YEARS."""
    t = _number(target, "The goal amount", minimum=0, strict_min=True)
    p = _number(principal, "The starting amount", minimum=0)
    c = _number(monthly_contribution, "The monthly amount", minimum=0)
    rate = _number(annual_rate_pct, "The yearly return", minimum=MIN_RATE_PCT, maximum=MAX_RATE_PCT)
    if p >= t:
        return 0.0
    r = rate / 100 / 12
    balance = p
    for month in range(1, MAX_YEARS * 12 + 1):
        balance = balance * (1 + r) + c
        if balance >= t:
            return month / 12
    return None
