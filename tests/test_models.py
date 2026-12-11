import math

import pytest

from optimal_market_making.models import (
    ArrivalParameters,
    avellaneda_stoikov_offsets,
)


def test_zero_risk_aversion_limit() -> None:
    quote = avellaneda_stoikov_offsets(
        inventory=4,
        time_to_maturity=1.0,
        gamma=0.0,
        sigma=2.0,
        k=2.0,
    )
    assert quote.bid == pytest.approx(0.5)
    assert quote.ask == pytest.approx(0.5)


def test_inventory_skews_quotes_toward_reducing_inventory() -> None:
    long_quote = avellaneda_stoikov_offsets(
        inventory=3,
        time_to_maturity=1.0,
        gamma=0.1,
        sigma=1.0,
        k=1.5,
    )
    flat_quote = avellaneda_stoikov_offsets(
        inventory=0,
        time_to_maturity=1.0,
        gamma=0.1,
        sigma=1.0,
        k=1.5,
    )
    assert long_quote.bid > flat_quote.bid
    assert long_quote.ask < flat_quote.ask


def test_inventory_skew_disappears_at_horizon() -> None:
    quote = avellaneda_stoikov_offsets(
        inventory=7,
        time_to_maturity=0.0,
        gamma=0.2,
        sigma=2.0,
        k=1.0,
    )
    expected = math.log1p(0.2) / 0.2
    assert quote.bid == pytest.approx(expected)
    assert quote.ask == pytest.approx(expected)


def test_quote_floor_is_applied() -> None:
    quote = avellaneda_stoikov_offsets(
        inventory=100,
        time_to_maturity=1.0,
        gamma=1.0,
        sigma=5.0,
        k=1.0,
        minimum_offset=0.01,
    )
    assert quote.ask == pytest.approx(0.01)


def test_fill_intensity_decreases_with_distance() -> None:
    arrival = ArrivalParameters(A=10.0, k=2.0)
    assert arrival.intensity(1.0) < arrival.intensity(0.5)
    assert arrival.intensity(0.0) == pytest.approx(10.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"A": 0.0, "k": 1.0},
        {"A": 1.0, "k": 0.0},
        {"A": -1.0, "k": 1.0},
    ],
)
def test_invalid_arrival_parameters(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ArrivalParameters(**kwargs)
