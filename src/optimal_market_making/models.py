from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ArrivalParameters:
    """Exponential fill-intensity parameters: lambda(delta) = A * exp(-k * delta)."""

    A: float
    k: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.A) or self.A <= 0.0:
            raise ValueError("A must be finite and positive")
        if not math.isfinite(self.k) or self.k <= 0.0:
            raise ValueError("k must be finite and positive")

    def intensity(self, offset: float) -> float:
        if not math.isfinite(offset) or offset < 0.0:
            raise ValueError("offset must be finite and non-negative")
        return self.A * math.exp(-self.k * offset)


@dataclass(frozen=True)
class QuoteOffsets:
    """Distances from the reference price. None means that side is not quoted."""

    bid: float | None
    ask: float | None

    def __post_init__(self) -> None:
        for name, value in (("bid", self.bid), ("ask", self.ask)):
            if value is not None and (not math.isfinite(value) or value < 0.0):
                raise ValueError(f"{name} offset must be finite and non-negative")


def avellaneda_stoikov_offsets(
    inventory: int,
    time_to_maturity: float,
    gamma: float,
    sigma: float,
    k: float,
    minimum_offset: float = 0.0,
) -> QuoteOffsets:
    """Return the standard approximate Avellaneda-Stoikov bid and ask offsets.

    The formula is the closed-form approximation commonly used with exponential
    order-arrival intensity. A non-negative floor is applied to avoid crossing the
    reference price. If the floor binds, the returned quote is no longer the
    unconstrained analytical quote.
    """
    if not math.isfinite(time_to_maturity) or time_to_maturity < 0.0:
        raise ValueError("time_to_maturity must be finite and non-negative")
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma must be finite and non-negative")
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be finite and non-negative")
    if not math.isfinite(k) or k <= 0.0:
        raise ValueError("k must be finite and positive")
    if not math.isfinite(minimum_offset) or minimum_offset < 0.0:
        raise ValueError("minimum_offset must be finite and non-negative")

    if gamma < 1e-12:
        base = 1.0 / k
    else:
        base = math.log1p(gamma / k) / gamma

    inventory_skew = gamma * sigma * sigma * time_to_maturity
    bid = base + (inventory + 0.5) * inventory_skew
    ask = base + (0.5 - inventory) * inventory_skew

    return QuoteOffsets(
        bid=max(minimum_offset, bid),
        ask=max(minimum_offset, ask),
    )
