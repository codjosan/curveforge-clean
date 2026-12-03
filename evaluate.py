"""Public correctness gates for curve calibration, quote risk, and replay."""

import argparse
import json
import math
from random import Random
from time import perf_counter

from curveforge import candidate, reference
from curveforge.contracts import Settings
from curveforge.diagnostics import (
    central_quote_risk, forward_bound_violations, numerical_quote_jacobian,
    objective_value, summary,
)
from curveforge.feed import shifted_market
from curveforge.fixtures import Tick, make_fixture, permuted, ticks_for
from curveforge.instruments import portfolio_pv


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verified_fit(market, settings, initial=None):
    fit = candidate.calibrate(market, settings, initial)
    require(fit.converged, f"Calibration did not converge for {market.label}")
    market.layout.pack(fit.bundle)
    require(not forward_bound_violations(fit.bundle, settings), "Forward bounds violated")
    actual = objective_value(market, fit.bundle, settings)
    require(math.isclose(fit.objective, actual, abs_tol=1e-8, rel_tol=1e-8),
            "Reported objective does not match independently priced objective")
    require(0 < fit.iterations <= settings.max_iterations, "Invalid iteration counter")
    require(fit.quote_evaluations > 0, "Quote evaluation counter missing")
    return fit


def exact_gate(seed, scale):
    records = []
    settings = Settings()
    for case in ("exact", "negative", "inverted"):
        fixture = make_fixture(seed, case, scale)
        market = permuted(fixture.market, seed + 88)
        fit = verified_fit(market, settings, market.layout.flat_start(-0.015))
        errors = summary(market, fit.bundle)
        require(errors["max_error_bp"] < 1e-5, f"{case}: quote error too large")
        expected = market.layout.pack(fixture.truth)
        received = market.layout.pack(fit.bundle)
        require(max(abs(a-b) for a, b in zip(expected, received, strict=True)) < 2e-7,
                f"{case}: recovered pillars do not match")
        records.append({"case": case, "max_error_bp": errors["max_error_bp"],
                        "evaluations": fit.quote_evaluations})
    return records


def jacobian_gate(seed, scale):
    fixture = make_fixture(seed, "noisy", scale)
    market = permuted(fixture.market, seed + 9)
    point = market.layout.pack(fixture.truth)
    analytical = candidate.quote_jacobian(market, point)
    numerical = numerical_quote_jacobian(market, point)
    require(len(analytical) == len(numerical), "Jacobian row count mismatch")
    maximum = 0.0
    for received, expected in zip(analytical, numerical, strict=True):
        require(len(received) == len(expected), "Jacobian column count mismatch")
        for result, target in zip(received, expected, strict=True):
            require(math.isclose(result, target, abs_tol=4e-8, rel_tol=4e-6),
                    "Quote Jacobian differs from central differences")
            maximum = max(maximum, abs(result - target))
    return {"rows": len(analytical), "columns": len(point), "max_error": maximum}


def robust_gate(seed, scale):
    records = []
    for case, loss in (("noisy", "linear"), ("outlier", "huber")):
        fixture = make_fixture(seed, case, scale)
        market = fixture.market
        settings = Settings(loss=loss, smoothness=8.0)
        fit = verified_fit(market, settings)
        oracle = reference.calibrate(market, settings)
        require(oracle.converged, "Interior reference fixture failed")
        require(fit.objective <= oracle.objective + 2e-5 * (1 + oracle.objective),
                "Objective worse than interior reference")
        shuffled = verified_fit(permuted(market, seed + 20), settings)
        require(math.isclose(shuffled.objective, fit.objective, abs_tol=2e-5),
                "Objective changed when quotes were reordered")
        records.append({"case": case, "objective": fit.objective,
                        "reference": oracle.objective})
    return records


def bounds_gate(seed, scale):
    fixture = make_fixture(seed, "inverted", scale)
    settings = Settings(max_forward=0.04, max_iterations=180)
    fit = verified_fit(fixture.market, settings)
    require(bool(fit.active_bounds), "Expected active constraints with a 4% forward cap")
    flat = fixture.market.layout.unpack(fixture.market.layout.flat_start(0.04))
    require(fit.objective < objective_value(fixture.market, flat, settings),
            "Constrained fit failed to improve over flat cap")
    return {"objective": fit.objective, "active_bounds": list(fit.active_bounds)}


def risk_gate(seed, scale):
    records = []
    for case, settings in (("exact", Settings()), ("noisy", Settings(smoothness=8.0)),
                           ("outlier", Settings(loss="huber", smoothness=8.0))):
        fixture = make_fixture(seed, case, scale)
        market, portfolio = fixture.market, fixture.portfolio
        fit = verified_fit(market, settings)
        risk = candidate.quote_risk(market, fit, iter(portfolio), settings)
        names = tuple(quote.name for quote in market.quotes)
        require(risk.values.keys() == set(names), "Expected one risk number per quote")
        require(math.isclose(risk.pv, portfolio_pv(fit.bundle, portfolio), abs_tol=1e-6),
                "Quote risk PV does not reconcile")
        sample = Random(seed).sample(names, min(7, len(names)))
        oracle = central_quote_risk(candidate.calibrate, market, fit, portfolio, settings,
                                    step_bp=0.02, names=sample)
        differences = []
        for name in sample:
            differences.append(abs(oracle[name] - risk.values[name]))
            require(math.isclose(oracle[name], risk.values[name], rel_tol=0.008, abs_tol=0.75),
                    f"{case}: incorrect quote risk for {name}")
        records.append({"case": case, "method": risk.method, "tested": len(sample),
                        "max_difference": max(differences)})
    return records


def replay_gate(seed, scale):
    fixture = make_fixture(seed, "exact", scale)
    settings = Settings()
    live = candidate.Replay(fixture.market, iter(fixture.portfolio), settings)
    market = fixture.market
    initial = live.snapshot()
    require(initial.sequence == 0 and initial.market == market, "Invalid initial snapshot")
    for tick in ticks_for(market, seed + 14, 12):
        changed = shifted_market(market, tick, tick.sequence - 1)
        actual = live.apply(tick)
        require(actual.sequence == tick.sequence and actual.market == changed,
                "Replay did not apply quote updates correctly")
        require(actual.fit.converged, "Replay ended with an unconverged fit")
        require(summary(changed, actual.fit.bundle)["max_error_bp"] < 1e-5,
                "Replay curve does not reprice")
        require(math.isclose(actual.pv, portfolio_pv(actual.fit.bundle, fixture.portfolio),
                             abs_tol=1e-7), "Replay PV does not reconcile")
        invalid = Tick(tick.sequence + 1, (("unknown-quote", 0.5),))
        try:
            live.apply(invalid)
        except ValueError:
            require(live.snapshot() == actual, "Rejected tick altered committed state")
        else:
            raise AssertionError("Replay accepted an invalid quote")
        market = changed
    require(initial.market == fixture.market and initial.sequence == 0, "Original snapshot mutated")
    return {"frames": live.snapshot().sequence}


GATES = {
    "exact": exact_gate,
    "jacobian": jacobian_gate,
    "robust": robust_gate,
    "bounds": bounds_gate,
    "risk": risk_gate,
    "replay": replay_gate,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", choices=("all", *GATES), default="all")
    parser.add_argument("--size", choices=("small", "full"), default="small")
    parser.add_argument("--seed", type=int, default=701)
    args = parser.parse_args()
    targets = tuple(GATES) if args.gate == "all" else (args.gate,)
    results = {}
    failed = False
    for name in targets:
        start = perf_counter()
        try:
            details = GATES[name](args.seed, args.size)
            record = {"status": "PASS", "details": details}
        except (AssertionError, NotImplementedError, ValueError, OverflowError) as error:
            record = {"status": "FAIL", "error": str(error)}
            failed = True
        results[name] = dict(record, seconds=perf_counter() - start)
    print(json.dumps({"seed": args.seed, "size": args.size, "gates": results}, indent=2))
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
