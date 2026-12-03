"""Measure quote-replay calibration against the slow independent baseline."""

import argparse
import json
import math
import platform
from statistics import median
from time import perf_counter

from curveforge import candidate, reference
from curveforge.contracts import Settings
from curveforge.diagnostics import summary
from curveforge.feed import shifted_market
from curveforge.fixtures import make_fixture, ticks_for
from curveforge.instruments import portfolio_pv


def run_reference(fixture, ticks, settings):
    market = fixture.market
    start = perf_counter()
    fit = reference.calibrate(market, settings)
    initial_seconds = perf_counter() - start
    if not fit.converged:
        raise ValueError("Initial reference calibration failed")
    records = []
    for tick in ticks:
        market = shifted_market(market, tick, tick.sequence - 1)
        previous = market.layout.pack(fit.bundle)
        start = perf_counter()
        fit = reference.calibrate(market, settings, previous)
        pv = portfolio_pv(fit.bundle, fixture.portfolio)
        elapsed = perf_counter() - start
        if not fit.converged:
            raise ValueError(f"Reference failed at tick {tick.sequence}")
        records.append((elapsed, fit.quote_evaluations, pv))
    return initial_seconds, records


def run_candidate(fixture, ticks, settings):
    start = perf_counter()
    live = candidate.Replay(fixture.market, fixture.portfolio, settings)
    initial_seconds = perf_counter() - start
    records = []
    for tick in ticks:
        start = perf_counter()
        snapshot = live.apply(tick)
        elapsed = perf_counter() - start
        if not snapshot.fit.converged or snapshot.sequence != tick.sequence:
            raise ValueError(f"Candidate failed at tick {tick.sequence}")
        if summary(snapshot.market, snapshot.fit.bundle)["max_error_bp"] > 1e-5:
            raise ValueError("Candidate repricing tolerance exceeded")
        records.append((elapsed, snapshot.fit.quote_evaluations, snapshot.pv))
    return initial_seconds, records


def metrics(initial, records):
    durations = sorted(row[0] for row in records)
    rank = math.ceil(0.95 * len(durations)) - 1
    return {"initial_seconds": initial, "total_tick_seconds": math.fsum(durations),
            "median_tick_seconds": median(durations), "p95_tick_seconds": durations[rank],
            "quote_evaluations": sum(row[1] for row in records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("small", "full"), default="small")
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    fixture = make_fixture(args.seed, "exact", args.size)
    ticks = tuple(ticks_for(fixture.market, args.seed + 100, args.frames))
    settings = Settings()
    reference_initial, oracle = run_reference(fixture, ticks, settings)
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "seed": args.seed, "frames": args.frames, "pillars": fixture.market.layout.size,
              "reference": metrics(reference_initial, oracle)}
    if not args.reference_only:
        candidate_initial, received = run_candidate(fixture, ticks, settings)
        for sequence, (expected, actual) in enumerate(zip(oracle, received, strict=True), 1):
            if not math.isclose(expected[2], actual[2], abs_tol=0.05, rel_tol=1e-9):
                raise ValueError(f"PV mismatch at sequence {sequence}")
        result["candidate"] = metrics(candidate_initial, received)
        result["speedup"] = (result["reference"]["total_tick_seconds"]
                             / result["candidate"]["total_tick_seconds"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
