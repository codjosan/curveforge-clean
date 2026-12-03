# CurveForge

A zero-dependency Python framework for coupled multi-curve yield curve calibration, quote-space sensitivity analysis, and stateful market-tick replay.

## Project Overview

CurveForge models a synthetic USD interest rate environment with three coupled curves:
- **OIS**: Overnight index swap curve used for all cash-flow discounting.
- **TERM3M**: 3-month projection curve for FRAs, 3M IRS floating legs, and tenor basis legs.
- **TERM6M**: 6-month projection curve for 6M deposits, FRAs, and tenor basis legs.

Each curve represents discount factors via piecewise-linear log-factors over calendar days (anchored at $1.0$ on the valuation date, with flat forward extrapolation beyond the final pillar). Instruments include deposits, FRAs, OIS swaps, single-currency IRS swaps, and 3M/6M tenor basis swaps with holiday calendars, modified-following rolls, end-of-month anchors, short stubs, and payment lags.

### Core Components

- `curveforge/contracts.py` — Immutable data contracts (`Settings`, `Fit`, `QuoteRisk`, `Snapshot`).
- `curveforge/dates.py` — Business-day calendars, day-count conventions (`ACT/360`, `ACT/365`), and coupon schedule generation.
- `curveforge/curves.py` — Log-factor curve representation, sparse interpolation weights, interval forwards, and parameter `Layout` packing/unpacking.
- `curveforge/instruments.py` — Instrument definitions, quote structures, par quote pricing, and signed portfolio PV valuation.
- `curveforge/fixtures.py` — Deterministic synthetic market generator (`exact`, `negative`, `inverted`, `noisy`, `outlier`), test portfolios, and tick streams.
- `curveforge/diagnostics.py` — Residuals, linear/Huber loss, forward smoothness penalties, finite-difference Jacobians, and bump-and-recalibrate quote risk.
- `curveforge/identifiability.py` — Pivoted Gram-Schmidt rank diagnostics for quote Jacobian identifiability.
- `curveforge/numerics.py` — Dense linear solvers, central differences, normal equations, and scalar root finding.
- `curveforge/reference.py` — Levenberg-Marquardt finite-difference reference solver for interior calibration.
- `curveforge/candidate.py` — Candidate implementation interface (`quote_jacobian`, `calibrate`, `quote_risk`, `Replay`).
- `curveforge/feed.py` — JSON Lines tick codec and atomic market shift application.
- `curveforge/pnl.py` — First-order quote-space P&L explain across consecutive replay snapshots.
- `curveforge/reports.py` — Structured JSON market, curve, cash-flow schedule, and portfolio reports.
- `SPEC.md` — Mathematical and behavioral specification for calibration, derivatives, quote risk, and replay.
- `inspect_market.py` — CLI utility to inspect synthetic markets, run reference fits, and export tick streams.
- `evaluate.py` — Verification suite checking exact repricing, Jacobians, robust fitting, forward bounds, quote PV01, and replay state transitions.
- `benchmark.py` — Latency and quote-evaluation benchmark comparing `candidate.Replay` against `reference.calibrate`.
- `tests/` — Unit test suite covering dates, curves, numerics, market pricing, identifiability, tick feeds, and P&L explain.

## Requirements

- Python 3.11 or newer (standard library only; no third-party dependencies required).

## Script Commands

Run all commands from the repository root directory:

```bash
# Inspect a synthetic market case using the generating curve
python inspect_market.py --case exact --size small

# Fit an outlier market with the reference solver and output JSON diagnostics
python inspect_market.py --case outlier --fit-reference

# Export a deterministic JSON Lines tick stream
python inspect_market.py --case exact --size small --ticks 8 --tick-output ticks.jsonl

# Run the reference solver benchmark across sequential market ticks
python benchmark.py --reference-only --size small --frames 3

# Run the full benchmark comparing candidate replay against the reference solver
python benchmark.py --size full --frames 8 --seed 701

# Run verification gates (individual gates: exact, jacobian, robust, bounds, risk, replay)
python evaluate.py --gate all --size small --seed 701
```

*(Note: `evaluate.py` and full `benchmark.py` runs require implementing the functions in `curveforge/candidate.py` per `SPEC.md`.)*

## Running Tests

Execute the unit test suite from the repository root using Python's built-in `unittest` runner:

```bash
python -m unittest discover -s tests -v
```
