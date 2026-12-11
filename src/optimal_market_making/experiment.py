from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from optimal_market_making.hjb import FiniteInventoryHJB, HJBConfig
from optimal_market_making.models import ArrivalParameters
from optimal_market_making.policies import (
    AvellanedaStoikovPolicy,
    FiniteInventoryHJBPolicy,
    SymmetricPolicy,
)
from optimal_market_making.simulator import MarketConfig, simulate


def run_benchmark(
    runs: int = 200,
    steps: int = 1000,
    seed: int = 17,
    output: str | Path = "results",
) -> dict[str, Any]:
    if runs < 2:
        raise ValueError("runs must be at least two")
    if steps < 10:
        raise ValueError("steps must be at least ten")

    arrival = ArrivalParameters(A=8.0, k=1.5)
    gamma = 0.1
    sigma = 1.5
    horizon = 1.0
    max_inventory = 10

    market = MarketConfig(
        horizon=horizon,
        steps=steps,
        volatility=sigma,
        initial_mid_price=100.0,
        max_inventory=max_inventory,
    )
    hjb_solver = FiniteInventoryHJB(
        HJBConfig(
            A=arrival.A,
            k=arrival.k,
            gamma=gamma,
            sigma=sigma,
            max_inventory=max_inventory,
            horizon=horizon,
            steps=max(steps, 500),
        )
    )

    policies = {
        "symmetric": SymmetricPolicy(arrival, max_inventory),
        "avellaneda_stoikov": AvellanedaStoikovPolicy(
            arrival=arrival,
            gamma=gamma,
            sigma=sigma,
            max_inventory=max_inventory,
        ),
        "finite_inventory_hjb": FiniteInventoryHJBPolicy(
            arrival=arrival,
            solver=hjb_solver,
        ),
    }

    rows: list[dict[str, float | int | str]] = []
    for run_index in range(runs):
        run_seed = seed + run_index
        for name, policy in policies.items():
            result = simulate(market, policy, run_seed)
            rows.append(
                {
                    "run": run_index,
                    "seed": run_seed,
                    "strategy": name,
                    **result.metrics(),
                }
            )

    summary: dict[str, Any] = {
        "configuration": {
            "runs": runs,
            "steps": steps,
            "seed": seed,
            "horizon": horizon,
            "arrival_A": arrival.A,
            "arrival_k": arrival.k,
            "gamma": gamma,
            "sigma": sigma,
            "max_inventory": max_inventory,
            "fee_per_fill": market.fee_per_fill,
            "permanent_impact_per_fill": market.permanent_impact_per_fill,
        },
        "strategies": {},
    }

    metric_names = (
        "total_pnl",
        "spread_capture",
        "price_pnl",
        "fees",
        "mean_abs_inventory",
        "max_abs_inventory",
        "total_fills",
    )

    for name in policies:
        strategy_rows = [row for row in rows if row["strategy"] == name]
        metrics: dict[str, dict[str, float]] = {}
        for metric in metric_names:
            values = np.asarray([float(row[metric]) for row in strategy_rows])
            metrics[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "standard_error": float(np.std(values, ddof=1) / np.sqrt(runs)),
            }
        summary["strategies"][name] = metrics

    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with (output_path / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare synthetic market-making policies."
    )
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    summary = run_benchmark(
        runs=args.runs,
        steps=args.steps,
        seed=args.seed,
        output=args.output,
    )
    for strategy, metrics in summary["strategies"].items():
        pnl = metrics["total_pnl"]
        inventory = metrics["mean_abs_inventory"]
        print(
            f"{strategy:24s} "
            f"mean_pnl={pnl['mean']:.6f} "
            f"pnl_std={pnl['std']:.6f} "
            f"mean_abs_inventory={inventory['mean']:.6f}"
        )


if __name__ == "__main__":
    main()
