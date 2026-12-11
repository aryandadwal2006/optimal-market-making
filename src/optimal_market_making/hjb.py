from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from optimal_market_making.models import QuoteOffsets


@dataclass(frozen=True)
class HJBConfig:
    A: float
    k: float
    gamma: float
    sigma: float
    max_inventory: int
    horizon: float
    steps: int
    terminal_inventory_penalty: float = 0.0

    def __post_init__(self) -> None:
        for name in ("A", "k", "horizon"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("gamma", "sigma", "terminal_inventory_penalty"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.max_inventory < 1:
            raise ValueError("max_inventory must be at least one")
        if self.steps < 1:
            raise ValueError("steps must be positive")


class FiniteInventoryHJB:
    """RK4 solver for a finite-inventory mean-variance market-making HJB.

    The value is expected spread revenue minus an integrated quadratic inventory
    risk penalty. This is not the exact CARA model from Guéant, Lehalle and
    Fernandez-Tapia.
    """

    def __init__(self, config: HJBConfig) -> None:
        self.config = config
        self.inventories = np.arange(
            -config.max_inventory, config.max_inventory + 1, dtype=np.int64
        )
        self.time_to_go = np.linspace(0.0, config.horizon, config.steps + 1)
        self.values = np.zeros((config.steps + 1, len(self.inventories)), dtype=float)
        self.values[0] = -0.5 * config.terminal_inventory_penalty * (
            self.inventories.astype(float) ** 2
        )
        self._solve()

    def _optimal_side(self, value_difference: float) -> tuple[float | None, float]:
        cfg = self.config
        offset = max(0.0, 1.0 / cfg.k - value_difference)
        value = cfg.A * math.exp(-cfg.k * offset) * (offset + value_difference)
        if value <= 0.0:
            return None, 0.0
        return offset, value

    def _rhs(self, values: np.ndarray) -> np.ndarray:
        cfg = self.config
        result = np.empty_like(values)

        for index, inventory in enumerate(self.inventories):
            bid_value = 0.0
            ask_value = 0.0

            if inventory < cfg.max_inventory:
                difference = values[index + 1] - values[index]
                _, bid_value = self._optimal_side(float(difference))

            if inventory > -cfg.max_inventory:
                difference = values[index - 1] - values[index]
                _, ask_value = self._optimal_side(float(difference))

            inventory_risk = (
                0.5 * cfg.gamma * cfg.sigma * cfg.sigma * float(inventory * inventory)
            )
            result[index] = bid_value + ask_value - inventory_risk

        return result

    def _solve(self) -> None:
        dt = self.config.horizon / self.config.steps

        for step in range(self.config.steps):
            current = self.values[step]
            k1 = self._rhs(current)
            k2 = self._rhs(current + 0.5 * dt * k1)
            k3 = self._rhs(current + 0.5 * dt * k2)
            k4 = self._rhs(current + dt * k3)
            next_values = current + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            if not np.all(np.isfinite(next_values)):
                raise FloatingPointError(
                    "HJB integration produced non-finite values; reduce the time step"
                )
            self.values[step + 1] = next_values

    def value_at(self, inventory: int, time_to_maturity: float) -> float:
        if abs(inventory) > self.config.max_inventory:
            raise ValueError("inventory is outside the configured limit")
        vector = self._values_at(time_to_maturity)
        index = inventory + self.config.max_inventory
        return float(vector[index])

    def _values_at(self, time_to_maturity: float) -> np.ndarray:
        if not math.isfinite(time_to_maturity):
            raise ValueError("time_to_maturity must be finite")
        tau = min(self.config.horizon, max(0.0, time_to_maturity))
        upper = int(np.searchsorted(self.time_to_go, tau, side="right"))
        if upper == 0:
            return self.values[0]
        if upper >= len(self.time_to_go):
            return self.values[-1]
        lower = upper - 1
        t0 = self.time_to_go[lower]
        t1 = self.time_to_go[upper]
        weight = (tau - t0) / (t1 - t0)
        return (1.0 - weight) * self.values[lower] + weight * self.values[upper]

    def quote(self, inventory: int, time_to_maturity: float) -> QuoteOffsets:
        cfg = self.config
        if abs(inventory) > cfg.max_inventory:
            raise ValueError("inventory is outside the configured limit")

        values = self._values_at(time_to_maturity)
        index = inventory + cfg.max_inventory

        bid = None
        ask = None

        if inventory < cfg.max_inventory:
            difference = float(values[index + 1] - values[index])
            bid, _ = self._optimal_side(difference)

        if inventory > -cfg.max_inventory:
            difference = float(values[index - 1] - values[index])
            ask, _ = self._optimal_side(difference)

        return QuoteOffsets(bid=bid, ask=ask)
