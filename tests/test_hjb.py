import math

import pytest

from optimal_market_making.hjb import FiniteInventoryHJB, HJBConfig


def make_solver(gamma: float = 0.1) -> FiniteInventoryHJB:
    return FiniteInventoryHJB(
        HJBConfig(
            A=8.0,
            k=2.0,
            gamma=gamma,
            sigma=1.0,
            max_inventory=5,
            horizon=1.0,
            steps=1000,
        )
    )


def test_hjb_quotes_are_symmetric_at_terminal_time() -> None:
    solver = make_solver()
    quote = solver.quote(inventory=0, time_to_maturity=0.0)
    assert quote.bid == pytest.approx(0.5)
    assert quote.ask == pytest.approx(0.5)


def test_hjb_skews_quotes_to_reduce_long_inventory() -> None:
    solver = make_solver(gamma=0.5)
    long_quote = solver.quote(inventory=2, time_to_maturity=0.8)
    flat_quote = solver.quote(inventory=0, time_to_maturity=0.8)
    assert long_quote.bid is not None
    assert long_quote.ask is not None
    assert flat_quote.bid is not None
    assert flat_quote.ask is not None
    assert long_quote.bid > flat_quote.bid
    assert long_quote.ask < flat_quote.ask


def test_inventory_bound_disables_risk_increasing_side() -> None:
    solver = make_solver()
    upper = solver.quote(inventory=5, time_to_maturity=0.5)
    lower = solver.quote(inventory=-5, time_to_maturity=0.5)
    assert upper.bid is None
    assert upper.ask is not None
    assert lower.ask is None
    assert lower.bid is not None


def test_hjb_value_grid_is_finite() -> None:
    solver = make_solver()
    assert solver.values.shape == (1001, 11)
    assert all(map(math.isfinite, solver.values.ravel()))


def test_invalid_hjb_grid_is_rejected() -> None:
    with pytest.raises(ValueError):
        HJBConfig(
            A=1.0,
            k=1.0,
            gamma=0.1,
            sigma=1.0,
            max_inventory=0,
            horizon=1.0,
            steps=10,
        )
