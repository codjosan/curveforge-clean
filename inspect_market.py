"""Inspect the synthetic generator or the finite-difference reference output."""

import argparse
import json
from pathlib import Path

from curveforge import reference
from curveforge.contracts import Settings
from curveforge.feed import encode
from curveforge.fixtures import MARKET_CASES, make_fixture, ticks_for
from curveforge.reports import market_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--size", choices=("small", "full"), default="small")
    parser.add_argument("--case", choices=MARKET_CASES, default="exact")
    parser.add_argument("--fit-reference", action="store_true")
    parser.add_argument("--include-schedules", action="store_true")
    parser.add_argument("--ticks", type=int, default=8)
    parser.add_argument("--tick-output", type=Path)
    args = parser.parse_args()
    fixture = make_fixture(args.seed, args.case, args.size)
    bundle = fixture.truth
    if args.fit_reference:
        loss = "huber" if args.case == "outlier" else "linear"
        fit = reference.calibrate(fixture.market, Settings(loss=loss))
        if not fit.converged:
            parser.error("Reference failed to converge")
        bundle = fit.bundle
    result = market_report(fixture.market, bundle, fixture.portfolio, args.include_schedules)
    result["seed"] = args.seed
    result["source"] = "reference-fit" if args.fit_reference else "synthetic-generating-curve"
    if args.tick_output is not None:
        lines = tuple(encode(tick) for tick in ticks_for(fixture.market, args.seed + 100, args.ticks))
        args.tick_output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
