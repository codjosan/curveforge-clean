# CurveForge candidate contract

## Curves and conventions

Maintain OIS for all discounting and separate TERM3M and TERM6M projection pseudo-discount factors. The anchor at as-of is exactly 1. Store the log factors after the anchor and interpolate linearly in calendar days. Beyond the last node extrapolate with the final interval log slope. Curve weights and layout packing are supplied. Log factors can be positive in negative-rate regimes.

Use the supplied Period objects as the pricing definition. They already account for holidays, end-of-month anchors, short stubs, two- or three-business-day payment lags, and leg-specific day counts. Do not move the maturity or pay date during calibration. A period's simple forward equals expm1(L(start)-L(end))/accrual.

FRA and deposit quotes are simple forwards. OIS and IRS par quotes equal the floating-leg PV divided by the fixed-leg annuity. Synthetic OIS projects from OIS and discounts each lagged floating payment. Basis quotes equal (3M PV - 6M PV) divided by the 6M-leg annuity. Both legs discount on OIS. Portfolio PV is signed currency on the supplied positions.

## Objective, bounds and solver

Residual r is (model_quote - market_mid) / (0.0001 * half_spread_bp). For linear loss the contribution is 0.5 * r^2. For Huber at threshold c use 0.5 * r^2 inside [-c, c] and c * (abs(r) - 0.5 * c) otherwise. Add 0.5 * smoothness times the sum of ((next_interval_forward - previous_interval_forward)/0.01)^2 on each curve separately.

An interval forward for bounds is minus the change in log-factor divided by ACT/365 over adjacent nodes, including the anchor. All interval forwards, including those of projection curves, must be within [min_forward,max_forward]. An allowable rate may be negative. A useful solver coordinate is interval forwards with simple box bounds, while the input initial and the public Jacobian stay in layout log coordinates.

Implement calibrate(market, settings, initial=None) as a deterministic local solve from either the supplied log-coordinate starting point or a reasonable default. Wrong-length or nonfinite initial inputs raise ValueError. An out-of-forward-bound finite initial vector of valid log factors can be projected or replaced with a deterministic feasible start. Invalid data raises ValueError. On solver exhaustion or failure to establish convergence return a feasible Fit with converged=False. Report the actual objective, positive iteration count, total scalar model quote evaluations used by the solve (each quote prediction counts once, including a prediction paired with a derivative), and active bounds as (curve_name, zero_based_interval_index) pairs. Count predicted quotes separately across trials, cached values count when first evaluated. At a solution, mark intervals within 1e-7 decimal rate of a bound. Full fit convergence must test feasible stationarity, not merely a small step at a hard bound.

quote_jacobian(market, parameters) returns a dense row-major iterable corresponding to current quote order and packed log-coordinate columns, in raw decimal quote units. Derive derivatives through sparse interpolation weights, projected floating coupons, discount weights and annuity quotients. A finite-difference implementation may be used for investigation. The final candidate must evaluate analytical or automatic derivatives. Preserve the supplied finite-difference code independently.

Exact, inverted and negative markets each have a square synthetic quote set and known generating pillars. Noisy and outlier fixtures add off-grid forward-starting rows. The outlier fixture includes an irreconcilable duplicate at a different price and must be treated as one observation under the stated loss.

## Quote risk

quote_risk(market, fit, positions, settings) returns QuoteRisk with values keyed by all quote IDs, portfolio pv in currency, and a method string. Each value is dPV for a positive 1bp movement in that market mid with all other market quotes fixed, after recalibration. It is a local derivative. Positions may be any single-pass iterable. Use the sensitivity of the optimum or an adjoint, including Huber influence and smoothing; benchmark against independent central bump-and-recalibrate. Recalibrating every quote in quote_risk is disallowed. A small number of bump tests outside that API is encouraged.

For active constraints, implement fixed-active-set sensitivity or raise a descriptive ValueError when local differentiability cannot be supported. State the policy for Huber breakpoints and constraint transitions. Do not silently substitute an unconstrained sensitivity on a bound. The public risk gate tests interior fits for linear, noisy regularized and Huber regularized cases.

## Replay and explain

Replay(market, positions, settings) calibrates even without an initial guess and stores a sequence-zero snapshot. Reject a failed initial fit. apply(tick) validates sequence and all quote IDs, builds the proposed book, warm-starts from the previous fit, and publishes a new immutable snapshot only after convergence and successful portfolio valuation. Invalid, nonfinite, skipped, duplicate, and failed ticks raise ValueError and leave the previous snapshot and sequence unchanged. Old snapshots remain valid. Do not replay or rebalance the portfolio. The supplied PV explain multiplies previous quote risk by the new tick's quote moves and reports the realized PV difference, predicted change and residual.

## Systems constraints

Use the existing public entry points from the evaluator. Avoid incorporating fixture truth or seed-dependent branches. Expose logs and counters sufficient to measure pricing work. Keep independent pricing, reference, fixture and evaluator unchanged. New dependencies, if used, must be declared and work offline in the execution environment; the reference tools require none.
