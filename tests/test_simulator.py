import numpy as np
import pytest

from optimal_market_making.models import ArrivalParameters
from optimal_market_making.policies import (
    AvellanedaStoikovPolicy,
    SymmetricPolicy,
)
from optimal_market_making.simulator import MarketConfig, simulate


def config(**overrides: float | int) -> MarketConfig:
    values: dict[str, float | int] = {
        "horizon": 1.0,
        "steps": 500,
        "volatility": 1.0,
        "initial_mid_price": 100.0,
        "max_inventory": 5,
        "fee_per_fill": 0.01,
    }
    values.update(overrides)
    return MarketConfig(**values)


def test_simulation_is_reproducible_for_a_fixed_seed() -> None:
    arrival = ArrivalParameters(A=8.0, k=1.5)
    policy = SymmetricPolicy(arrival, max_inventory=5)
    first = simulate(config(), policy, seed=123)
    second = simulate(config(), policy, seed=123)
    np.testing.assert_array_equal(first.mid_prices, second.mid_prices)
    np.testing.assert_array_equal(first.inventories, second.inventories)
    np.testing.assert_array_equal(first.cash, second.cash)


def test_inventory_respects_hard_bounds() -> None:
    arrival = ArrivalParameters(A=1000.0, k=0.1)
    policy = SymmetricPolicy(arrival, max_inventory=3)
    result = simulate(
        config(steps=100, max_inventory=3, fee_per_fill=0.0),
        policy,
        seed=11,
    )
    assert int(np.max(result.inventories)) <= 3
    assert int(np.min(result.inventories)) >= -3


@pytest.mark.parametrize("impact", [0.0, 0.02, -0.02])
def test_mark_to_market_accounting_identity(impact: float) -> None:
    arrival = ArrivalParameters(A=8.0, k=1.5)
    policy = AvellanedaStoikovPolicy(
        arrival=arrival,
        gamma=0.1,
        sigma=1.0,
        max_inventory=5,
    )
    result = simulate(
        config(permanent_impact_per_fill=impact),
        policy,
        seed=41,
    )
    metrics = result.metrics()
    assert metrics["accounting_error"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["total_pnl"] == pytest.approx(
        metrics["spread_capture"] + metrics["price_pnl"] - metrics["fees"],
        abs=1e-9,
    )


def test_fee_reduces_pnl_by_fee_amount() -> None:
    arrival = ArrivalParameters(A=8.0, k=1.5)
    policy = SymmetricPolicy(arrival, max_inventory=5)
    no_fee = simulate(config(fee_per_fill=0.0), policy, seed=9)
    with_fee = simulate(config(fee_per_fill=0.25), policy, seed=9)
    fills = no_fee.metrics()["total_fills"]
    assert with_fee.metrics()["total_pnl"] == pytest.approx(
        no_fee.metrics()["total_pnl"] - 0.25 * fills
    )


def test_policy_and_simulator_inventory_limits_must_match() -> None:
    policy = SymmetricPolicy(ArrivalParameters(A=8.0, k=1.5), max_inventory=4)
    with pytest.raises(ValueError):
        simulate(config(max_inventory=5), policy, seed=1)
