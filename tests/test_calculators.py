import math

import pytest

from src.core.calculators import (CalculationError, future_value, required_monthly_contribution,
                                  years_to_goal)


def test_zero_return_is_simple_addition():
    assert future_value(1000, 100, 0, 1) == 1000 + 100 * 12


def test_known_compound_value():
    # 10,000 at 12%/yr compounded monthly for 1 year, no contributions = 10,000 * 1.01**12
    assert future_value(10_000, 0, 12, 1) == pytest.approx(10_000 * 1.01 ** 12)


def test_contributions_grow_with_return():
    assert future_value(0, 100, 6, 10) > 100 * 120  # more than just the money put in


def test_required_contribution_round_trips_with_future_value():
    c = required_monthly_contribution(50_000, 5_000, 5, 10)
    assert future_value(5_000, c, 5, 10) == pytest.approx(50_000, rel=1e-9)


def test_required_contribution_zero_when_already_there():
    assert required_monthly_contribution(1_000, 10_000, 5, 5) == 0.0


def test_required_contribution_zero_rate():
    assert required_monthly_contribution(12_000, 0, 0, 1) == pytest.approx(1_000)


def test_years_to_goal_matches_future_value():
    years = years_to_goal(50_000, 5_000, 300, 6)
    assert years is not None
    assert future_value(5_000, 300, 6, years) >= 50_000 - 1e-6
    assert future_value(5_000, 300, 6, years - 1 / 12) < 50_000


def test_years_to_goal_edge_cases():
    assert years_to_goal(1_000, 5_000, 0, 5) == 0.0  # already there
    assert years_to_goal(1_000_000, 0, 0, 0) is None  # never gets there
    assert years_to_goal(1_000_000, 0, 1, 0) is None  # would take over 100 years


@pytest.mark.parametrize("call", [
    lambda: future_value(-1, 0, 5, 5),
    lambda: future_value(0, -5, 5, 5),
    lambda: future_value(0, 0, 5, 0),
    lambda: future_value(0, 0, 5, 101),
    lambda: future_value(0, 0, 80, 5),
    lambda: future_value(float("nan"), 0, 5, 5),
    lambda: future_value("1000", 0, 5, 5),
    lambda: required_monthly_contribution(0, 0, 5, 5),
    lambda: years_to_goal(-5, 0, 0, 5),
])
def test_bad_inputs_raise_friendly_errors(call):
    with pytest.raises(CalculationError):
        call()


def test_tiny_years_round_to_at_least_one_month():
    assert math.isfinite(future_value(100, 10, 5, 0.01))
