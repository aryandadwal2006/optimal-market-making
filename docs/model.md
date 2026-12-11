# Model specification

## 1. Arrival process

A quote at distance \(\delta\geq 0\) from the reference price receives fills according to a Poisson process with intensity

\[
\lambda(\delta)=A e^{-k\delta}.
\]

The bid and ask processes are conditionally independent in the baseline. The parameters \(A\) and \(k\) are assumed known by the policies. Parameter estimation is outside the scope of this repository.

## 2. Avellaneda–Stoikov quotes

The reference price is arithmetic Brownian motion:

\[
dS_t=\sigma dW_t.
\]

The commonly used approximate optimal offsets are

\[
\delta_b =
\frac{\ln(1+\gamma/k)}{\gamma}
+\left(q+\frac12\right)\gamma\sigma^2(T-t),
\]

\[
\delta_a =
\frac{\ln(1+\gamma/k)}{\gamma}
+\left(\frac12-q\right)\gamma\sigma^2(T-t).
\]

At \(\gamma=0\), the first term is interpreted by continuity as \(1/k\). A non-negative quote floor can be applied. When it binds, the policy differs from the unconstrained formula.

The parameters use the model's price and time units. In particular, \(\sigma\) is price units per square-root time and \(A\) is arrivals per time unit.

## 3. Finite-inventory HJB

This repository also solves a separate mean-variance control problem. Let \(q\in\{-Q,\ldots,Q\}\). The objective is expected spread revenue less the running penalty

\[
\frac{\gamma}{2}\sigma^2q^2.
\]

For a bid fill, inventory changes from \(q\) to \(q+1\), while the immediate mark-to-mid spread revenue is \(\delta_b\). The ask side is analogous. The time-to-go value function satisfies

\[
\begin{aligned}
\partial_\tau V_q
={}&
\max_{\delta_b\geq0}
 A e^{-k\delta_b}
 \left(\delta_b+V_{q+1}-V_q\right)\\
&+
\max_{\delta_a\geq0}
 A e^{-k\delta_a}
 \left(\delta_a+V_{q-1}-V_q\right)
-\frac{\gamma}{2}\sigma^2q^2.
\end{aligned}
\]

At \(q=Q\), the bid term is omitted. At \(q=-Q\), the ask term is omitted. Terminal values are zero unless a terminal inventory penalty is configured.

For one side, write \(\Delta V\) for the value change after a fill. The unconstrained first-order condition is

\[
1-k(\delta+\Delta V)=0,
\]

so the optimal offset is

\[
\delta^*=\frac{1}{k}-\Delta V.
\]

The implementation constrains \(\delta\geq0\) and allows the side to remain unquoted when its maximized contribution is non-positive.

The ODE is integrated in time-to-go with classical RK4. The returned policy linearly interpolates the value vector between integration times.

This HJB is a finite-state, mean-variance benchmark. It is not the exact CARA/exponential-utility model of Guéant, Lehalle and Fernandez-Tapia.

## 4. Discrete simulator

The simulator fixes quotes over each interval of length \(\Delta t\). Conditional on the quotes, the number of fills on each side is drawn from a Poisson distribution with mean \(\lambda(\delta)\Delta t\). Fills are capped at the remaining inventory capacity.

Cash and inventory are updated at the current reference price plus or minus the quote distance. The reference price then receives a Gaussian increment with variance \(\sigma^2\Delta t\). Optional permanent flow impact is added after fills.

This timing convention means the simulation is an approximation to the continuous-time model. It does not model queue position or intra-step quote updates. Results should be checked as the step size is reduced.

## 5. Accounting identity

For each interval, spread capture is the sum of quote distance times fill quantity. Price PnL is post-fill inventory times the subsequent reference-price change. Fees are deducted from cash.

With equity defined as cash plus inventory marked at the reference price,

\[
\mathrm{PnL}
=
\mathrm{spread\ capture}
+\mathrm{price\ PnL}
-\mathrm{fees}.
\]

The test suite checks this identity numerically.

## 6. What the tests establish

The tests check mathematical limits, quote skew, inventory bounds, deterministic seeding and accounting consistency. They do not prove that the model assumptions describe an actual exchange or that any policy is profitable in live trading.
