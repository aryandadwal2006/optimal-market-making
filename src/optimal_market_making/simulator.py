from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from optimal_market_making.models import QuoteOffsets
from optimal_market_making.policies import QuotePolicy


@dataclass(frozen=True)
class MarketConfig:
    horizon: float = 1.0
    steps: int = 1000
    volatility: float = 1.0
    initial_mid_price: float = 100.0
    max_inventory: int = 10
    fee_per_fill: float = 0.0
    permanent_impact_per_fill: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.horizon) or self.horizon <= 0.0:
            raise ValueError("horizon must be finite and positive")
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if not math.isfinite(self.volatility) or self.volatility < 0.0:
            raise ValueError("volatility must be finite and non-negative")
        if not math.isfinite(self.initial_mid_price):
            raise ValueError("initial_mid_price must be finite")
        if self.max_inventory < 1:
            raise ValueError("max_inventory must be at least one")
        if not math.isfinite(self.fee_per_fill) or self.fee_per_fill < 0.0:
            raise ValueError("fee_per_fill must be finite and non-negative")
        if not math.isfinite(self.permanent_impact_per_fill):
            raise ValueError("permanent_impact_per_fill must be finite")


@dataclass
class SimulationResult:
    times: np.ndarray
    mid_prices: np.ndarray
    inventories: np.ndarray
    cash: np.ndarray
    equity: np.ndarray
    bid_offsets: np.ndarray
    ask_offsets: np.ndarray
    bid_fills: np.ndarray
    ask_fills: np.ndarray
    spread_capture_by_step: np.ndarray
    price_pnl_by_step: np.ndarray
    fees_by_step: np.ndarray

    def metrics(self) -> dict[str, float | int]:
        total_pnl = float(self.equity[-1] - self.equity[0])
        spread_capture = float(np.sum(self.spread_capture_by_step))
        price_pnl = float(np.sum(self.price_pnl_by_step))
        fees = float(np.sum(self.fees_by_step))
        return {
            "total_pnl": total_pnl,
            "spread_capture": spread_capture,
            "price_pnl": price_pnl,
            "fees": fees,
            "accounting_error": total_pnl - (spread_capture + price_pnl - fees),
            "mean_abs_inventory": float(np.mean(np.abs(self.inventories))),
            "max_abs_inventory": int(np.max(np.abs(self.inventories))),
            "bid_fills": int(np.sum(self.bid_fills)),
            "ask_fills": int(np.sum(self.ask_fills)),
            "total_fills": int(np.sum(self.bid_fills) + np.sum(self.ask_fills)),
        }


def _poisson_count(
    rng: np.random.Generator,
    intensity: float,
    dt: float,
    available_capacity: int,
) -> int:
    if available_capacity <= 0 or intensity <= 0.0:
        return 0
    return min(int(rng.poisson(intensity * dt)), available_capacity)


def simulate(
    config: MarketConfig,
    policy: QuotePolicy,
    seed: int,
) -> SimulationResult:
    if config.max_inventory != policy.max_inventory:
        raise ValueError("config.max_inventory must match policy.max_inventory")

    rng_fills, rng_price = (
        np.random.default_rng(child_seed)
        for child_seed in np.random.SeedSequence(seed).spawn(2)
    )

    dt = config.horizon / config.steps
    times = np.linspace(0.0, config.horizon, config.steps + 1)
    mid_prices = np.empty(config.steps + 1, dtype=float)
    inventories = np.zeros(config.steps + 1, dtype=np.int64)
    cash = np.zeros(config.steps + 1, dtype=float)
    equity = np.empty(config.steps + 1, dtype=float)

    bid_offsets = np.full(config.steps, np.nan, dtype=float)
    ask_offsets = np.full(config.steps, np.nan, dtype=float)
    bid_fills = np.zeros(config.steps, dtype=np.int64)
    ask_fills = np.zeros(config.steps, dtype=np.int64)
    spread_capture = np.zeros(config.steps, dtype=float)
    price_pnl = np.zeros(config.steps, dtype=float)
    fees = np.zeros(config.steps, dtype=float)

    mid_prices[0] = config.initial_mid_price
    equity[0] = cash[0] + inventories[0] * mid_prices[0]

    for step in range(config.steps):
        inventory = int(inventories[step])
        mid = float(mid_prices[step])
        tau = config.horizon - times[step]
        quotes: QuoteOffsets = policy.quote(inventory, tau)

        if quotes.bid is not None:
            bid_offsets[step] = quotes.bid
            bid_intensity = policy.arrival.intensity(quotes.bid)
        else:
            bid_intensity = 0.0

        if quotes.ask is not None:
            ask_offsets[step] = quotes.ask
            ask_intensity = policy.arrival.intensity(quotes.ask)
        else:
            ask_intensity = 0.0

        n_bid = _poisson_count(
            rng_fills,
            bid_intensity,
            dt,
            config.max_inventory - inventory,
        )
        n_ask = _poisson_count(
            rng_fills,
            ask_intensity,
            dt,
            config.max_inventory + inventory,
        )

        bid_fills[step] = n_bid
        ask_fills[step] = n_ask
        next_inventory = inventory + n_bid - n_ask

        if quotes.bid is not None:
            cash[step + 1] = cash[step] - n_bid * (mid - quotes.bid)
        else:
            cash[step + 1] = cash[step]

        if quotes.ask is not None:
            cash[step + 1] += n_ask * (mid + quotes.ask)

        spread_capture[step] = (
            (0.0 if quotes.bid is None else n_bid * quotes.bid)
            + (0.0 if quotes.ask is None else n_ask * quotes.ask)
        )
        fees[step] = config.fee_per_fill * (n_bid + n_ask)

        brownian_move = (
            config.volatility * math.sqrt(dt) * float(rng_price.standard_normal())
        )
        flow_impact = config.permanent_impact_per_fill * (n_ask - n_bid)
        next_mid = mid + brownian_move + flow_impact

        price_pnl[step] = next_inventory * (next_mid - mid)
        cash[step + 1] -= fees[step]
        inventories[step + 1] = next_inventory
        mid_prices[step + 1] = next_mid
        equity[step + 1] = cash[step + 1] + next_inventory * next_mid

    return SimulationResult(
        times=times,
        mid_prices=mid_prices,
        inventories=inventories,
        cash=cash,
        equity=equity,
        bid_offsets=bid_offsets,
        ask_offsets=ask_offsets,
        bid_fills=bid_fills,
        ask_fills=ask_fills,
        spread_capture_by_step=spread_capture,
        price_pnl_by_step=price_pnl,
        fees_by_step=fees,
    )
