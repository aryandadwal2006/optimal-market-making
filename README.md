# Optimal Market Making

Research implementation of inventory-aware market making under Poisson order arrivals and a diffusive reference price.

The project contains two distinct quoting models:

1. The closed-form Avellaneda–Stoikov quote approximation.
2. A finite-inventory Hamilton–Jacobi–Bellman (HJB) model for a mean-variance objective.

Both are evaluated in the same synthetic market simulator. The simulator is deliberately small enough to inspect and test. It is not an exchange emulator and does not establish profitability in live markets.

## Models

### Avellaneda–Stoikov

The reference price follows

\[
dS_t = \sigma dW_t.
\]

At quote distance \(\delta\), fills arrive with intensity

\[
\lambda(\delta) = A e^{-k\delta}.
\]

For risk aversion \(\gamma\), inventory \(q\), and time to horizon \(\tau\), the standard approximate offsets are

\[
\begin{aligned}
\delta_b &= \frac{\log(1+\gamma/k)}{\gamma}
             + (q+\tfrac12)\gamma\sigma^2\tau, \\
\delta_a &= \frac{\log(1+\gamma/k)}{\gamma}
             + (\tfrac12-q)\gamma\sigma^2\tau.
\end{aligned}
\]

The continuous limit at \(\gamma=0\) is \(1/k\). A configurable non-negative quote floor prevents the policy from crossing the reference price. The floor changes the analytical offsets whenever it binds.

### Finite-inventory HJB

The second model solves a finite-inventory control problem with the objective

\[
\mathbb{E}\left[
  \text{spread revenue}
  - \frac{\gamma}{2}\int_0^T \sigma^2 q_t^2\,dt
\right].
\]

Let \(V_q(\tau)\) denote the value at inventory \(q\) and time-to-go \(\tau\). The equation is

\[
\frac{dV_q}{d\tau}
=
\max_{\delta_b\geq 0}
 A e^{-k\delta_b}
 \left(\delta_b + V_{q+1}-V_q\right)
+
\max_{\delta_a\geq 0}
 A e^{-k\delta_a}
 \left(\delta_a + V_{q-1}-V_q\right)
-
\frac{\gamma}{2}\sigma^2q^2.
\]

The bid term is disabled at the upper inventory limit and the ask term is disabled at the lower limit. The code integrates this finite system backwards from zero terminal value using a fourth-order Runge–Kutta scheme.

This is an explicitly stated mean-variance HJB benchmark. It is not presented as an implementation of the Guéant–Lehalle–Fernandez-Tapia CARA model.

For an unconstrained side, the maximizing offset is

\[
\delta^* = \frac{1}{k} - \Delta V.
\]

The implementation enforces \(\delta^*\geq 0\) and suppresses a quote when quoting has non-positive value.

## Simulator

At each control step:

- The policy chooses bid and ask distances from the current reference price.
- Bid-side and ask-side fills are independent Poisson counts with their respective intensities.
- Fills are capped by the inventory limit.
- Cash and inventory are updated at the quoted prices.
- The reference price receives a Brownian increment.
- An optional permanent flow-impact term moves the reference price in the direction of aggressive order flow.

The default impact is zero. Set it to a non-zero value only for a clearly labelled stress experiment.

The simulator holds quotes fixed during each time step. It is therefore a time-discretized model. Reduce the step size and check convergence before relying on results.

## Installation

Requires Python 3.10 or newer.

~~~bash
python -m pip install -e ".[dev]"
~~~

## Run the benchmark

~~~bash
market-making-benchmark --runs 200 --steps 1000 --seed 17 --output results
~~~

The command compares:

- Symmetric quotes at 1/k.
- Avellaneda–Stoikov quotes.
- Finite-inventory HJB quotes.

It writes summary.json and runs.csv to the output directory. The summary reports episode PnL, spread capture, price PnL, fees, inventory statistics and fill counts. Episode-level results are not an annualized Sharpe ratio.

Run one simulation from Python:

~~~python
from optimal_market_making import (
    ArrivalParameters,
    AvellanedaStoikovPolicy,
    MarketConfig,
    simulate,
)

arrivals = ArrivalParameters(A=8.0, k=1.5)
policy = AvellanedaStoikovPolicy(
    arrival=arrivals,
    gamma=0.1,
    sigma=1.5,
    max_inventory=10,
)
result = simulate(
    config=MarketConfig(
        horizon=1.0,
        steps=1000,
        volatility=1.5,
        max_inventory=10,
    ),
    policy=policy,
    seed=7,
)
print(result.metrics())
~~~

## Tests

~~~bash
pytest
~~~

Tests cover:

- The zero-risk-aversion limit of the Avellaneda–Stoikov offsets.
- Inventory skew and horizon dependence.
- Monotonicity of fill intensity.
- HJB zero-risk solution.
- Inventory constraints.
- Seed reproducibility.
- Cash, inventory and mark-to-market accounting.

## Scope and limitations

The model assumes:

- A single reference price with Brownian diffusion.
- Exponential fill intensity as a function of quote distance.
- Independent Poisson bid and ask arrivals conditional on the quotes.
- Unit-sized fills.
- Quotes remain unchanged within a simulation step.
- No queue priority, partial fills, competing market makers, exchange fees by venue, funding, or endogenous order-flow response in the baseline.

The optional permanent-impact parameter is a stress mechanism, not a calibrated impact model.

Synthetic experiments verify implementation behavior against the specified model. They do not validate the assumptions against exchange data and do not demonstrate live-trading profitability.

## References

- Marco Avellaneda and Sasha Stoikov. “High-frequency trading in a limit order book.” *Quantitative Finance*, 8(3), 217–224, 2008. DOI: [10.1080/14697680701381228](https://doi.org/10.1080/14697680701381228).
- Olivier Guéant, Charles-Albert Lehalle, and Joaquin Fernandez-Tapia. “Dealing with the inventory risk: a solution to the market making problem.” *Mathematics and Financial Economics*, 7, 477–507, 2013. DOI: [10.1007/s11579-012-0087-0](https://doi.org/10.1007/s11579-012-0087-0).

The finite-inventory HJB in this repository is derived from the mean-variance objective stated above. The second reference is relevant background, not a claim that the implementation reproduces that paper's exact model.
