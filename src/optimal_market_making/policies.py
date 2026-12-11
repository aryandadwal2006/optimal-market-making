from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

from optimal_market_making.hjb import FiniteInventoryHJB
from optimal_market_making.models import (
    ArrivalParameters,
    QuoteOffsets,
    avellaneda_stoikov_offsets,
)


class QuotePolicy(Protocol):
    arrival: ArrivalParameters
    max_inventory: int

    def quote(self, inventory: int, time_to_maturity: float) -> QuoteOffsets:
        ...


@dataclass(frozen=True)
class SymmetricPolicy:
    """Risk-neutral symmetric benchmark with offsets equal to 1/k."""

    arrival: ArrivalParameters
    max_inventory: int

    def __post_init__(self) -> None:
        if self.max_inventory < 1:
            raise ValueError("max_inventory must be at least one")

    def quote(self, inventory: int, time_to_maturity: float) -> QuoteOffsets:
        if abs(inventory) > self.max_inventory:
            raise ValueError("inventory is outside the configured limit")
        offset = 1.0 / self.arrival.k
        bid = None if inventory >= self.max_inventory else offset
        ask = None if inventory <= -self.max_inventory else offset
        return QuoteOffsets(bid=bid, ask=ask)


@dataclass(frozen=True)
class AvellanedaStoikovPolicy:
    arrival: ArrivalParameters
    gamma: float
    sigma: float
    max_inventory: int
    minimum_offset: float = 0.0

    def __post_init__(self) -> None:
        if self.max_inventory < 1:
            raise ValueError("max_inventory must be at least one")
        for name in ("gamma", "sigma", "minimum_offset"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")

    def quote(self, inventory: int, time_to_maturity: float) -> QuoteOffsets:
        if abs(inventory) > self.max_inventory:
            raise ValueError("inventory is outside the configured limit")

        offsets = avellaneda_stoikov_offsets(
            inventory=inventory,
            time_to_maturity=time_to_maturity,
            gamma=self.gamma,
            sigma=self.sigma,
            k=self.arrival.k,
            minimum_offset=self.minimum_offset,
        )
        return QuoteOffsets(
            bid=None if inventory >= self.max_inventory else offsets.bid,
            ask=None if inventory <= -self.max_inventory else offsets.ask,
        )


@dataclass(frozen=True)
class FiniteInventoryHJBPolicy:
    arrival: ArrivalParameters
    solver: FiniteInventoryHJB

    def __post_init__(self) -> None:
        config = self.solver.config
        if not math.isclose(self.arrival.A, config.A, rel_tol=1e-12, abs_tol=0.0):
            raise ValueError("arrival.A must match the HJB intensity parameter A")
        if not math.isclose(self.arrival.k, config.k, rel_tol=1e-12, abs_tol=0.0):
            raise ValueError("arrival.k must match the HJB intensity parameter k")

    @property
    def max_inventory(self) -> int:
        return self.solver.config.max_inventory

    def quote(self, inventory: int, time_to_maturity: float) -> QuoteOffsets:
        return self.solver.quote(inventory, time_to_maturity)
