"""Deterministic synthetic markets, deliberately unaligned coupon dates, and replay."""

from dataclasses import dataclass, replace
from datetime import date
import math
from random import Random

from curveforge.curves import CURVES, Layout
from curveforge.dates import Count, Period, add_months, schedule, teaching_calendar, year_fraction
from curveforge.instruments import BP, Instrument, Kind, Market, Position, Quote, model_quote


ASOF = date(2028, 1, 31)
CALENDAR = teaching_calendar(2027, 2062)
PILLAR_MONTHS = (
    (1, 3, 6, 12, 24, 36, 60, 84, 120, 180, 240, 360),
    (3, 6, 12, 24, 36, 60, 84, 120, 180, 240, 360),
    (6, 12, 24, 36, 60, 84, 120, 180, 240, 360),
)
SHORT_MONTHS = ((1, 3, 6), (3, 6, 12), (6, 12))
MARKET_CASES = ("exact", "negative", "inverted", "noisy", "outlier")


@dataclass(frozen=True)
class Fixture:
    market: Market
    truth: object
    portfolio: tuple[Position, ...]


@dataclass(frozen=True)
class Tick:
    sequence: int
    shifts_bp: tuple[tuple[str, float], ...]


def grid_date(months):
    return CALENDAR.adjust(add_months(ASOF, months, end_of_month=True))


def build_layout(scale="full"):
    if scale not in ("small", "full"):
        raise ValueError("Unknown market size")
    months = PILLAR_MONTHS if scale == "full" else tuple(grid[:6] for grid in PILLAR_MONTHS)
    return Layout(ASOF, tuple(tuple(grid_date(month) for month in grid) for grid in months)), months


def single(name, kind, index, start_month, end_month):
    start = ASOF if start_month == 0 else grid_date(start_month)
    end = grid_date(end_month)
    period = Period(start, end, CALENDAR.advance(end, 2), year_fraction(start, end, Count.ACT360))
    return Instrument(name, kind, index, (period,))


def swap(name, index, maturity, start_month=0):
    start = add_months(ASOF, start_month, end_of_month=True)
    end = add_months(ASOF, maturity, end_of_month=True)
    kind = Kind.OIS if index == "OIS" else Kind.IRS
    floating_months = {"OIS": 12, "TERM3M": 3, "TERM6M": 6}[index]
    floating = schedule(start, end, floating_months, CALENDAR, pay_lag=2,
                        end_of_month=True, front_stub=bool(start_month))
    fixed = schedule(start, end, 12, CALENDAR, basis=Count.ACT365, pay_lag=2,
                     end_of_month=True, front_stub=bool(start_month))
    return Instrument(name, kind, index, floating, fixed)


def basis_swap(name, maturity, start_month=0):
    start = add_months(ASOF, start_month, end_of_month=True)
    end = add_months(ASOF, maturity, end_of_month=True)
    three = schedule(start, end, 3, CALENDAR, pay_lag=2, end_of_month=True)
    six = schedule(start, end, 6, CALENDAR, pay_lag=3, end_of_month=True, front_stub=True)
    return Instrument(name, Kind.BASIS, "TERM3M", three, other_index="TERM6M", other=six)


def primary_instruments(months_by_curve):
    for index, months, shorts in zip(CURVES, months_by_curve, SHORT_MONTHS, strict=True):
        for previous, month in zip((0,) + months, months):
            name = f"{index}-{month:03d}M"
            if month in shorts:
                kind = Kind.DEPOSIT if previous == 0 or index == "OIS" else Kind.FRA
                yield single(name, kind, index, previous if kind == Kind.FRA else 0, month)
            elif index == "TERM6M":
                yield basis_swap(name, month)
            else:
                yield swap(name, index, month)


def extra_instruments(months_by_curve):
    half_steps = ((9, 18, 30), (9, 18, 30), (9, 18, 30))
    for index, months, steps in zip(CURVES, months_by_curve, half_steps, strict=True):
        for month in steps + (48, 72, 108, 150, 210, 300):
            if month >= months[-1]:
                continue
            yield swap(f"{index}-FWD-{month:03d}M", index, month, start_month=2)
    for month in (15, 27, 54, 96, 144, 276):
        if month < months_by_curve[-1][-1]:
            yield basis_swap(f"BASIS-FWD-{month:03d}M", month, start_month=1)


def truth_bundle(layout, seed, case):
    rng = Random(seed)
    parameters = []
    for index, grid in enumerate(layout.grids):
        shift = rng.uniform(-0.001, 0.001) + index * 0.00175
        previous_time = 0.0
        log_factor = 0.0
        for pillar in grid:
            time = (pillar - layout.asof).days / 365
            middle = (time + previous_time) / 2
            if case == "negative":
                forward = -0.012 + 0.026 * (1 - math.exp(-middle / 6))
            elif case == "inverted":
                forward = 0.06 - 0.033 * (1 - math.exp(-middle / 3))
            else:
                forward = 0.027 + 0.014 * (1 - math.exp(-middle / 8))
            forward += shift + 0.0015 * math.sin(middle * 0.6 + index)
            log_factor -= forward * (time - previous_time)
            parameters.append(log_factor)
            previous_time = time
    return layout.unpack(parameters)


def portfolio_for(months, truth):
    max_month = months[0][-1]
    instruments = (
        swap("BOOK-OIS", "OIS", min(65, max_month), start_month=1),
        swap("BOOK-IRS3", "TERM3M", min(81, max_month), start_month=2),
        swap("BOOK-IRS6", "TERM6M", min(53, max_month), start_month=5),
        basis_swap("BOOK-BASIS", min(63, max_month), start_month=2),
        single("BOOK-FRA", Kind.FRA, "TERM3M", 4, 7),
    )
    terms = ((40e6, 4.0), (-55e6, -7.0), (32e6, 5.0), (-28e6, 2.0), (80e6, -1.0))
    return tuple(Position(instrument, model_quote(truth, instrument) + BP * shift, notional)
                 for instrument, (notional, shift) in zip(instruments, terms, strict=True))


def make_fixture(seed=701, case="exact", scale="full"):
    if case not in MARKET_CASES:
        raise ValueError(f"Unknown market case {case}")
    layout, months = build_layout(scale)
    truth = truth_bundle(layout, seed, case)
    rng = Random(seed + 91)
    instruments = tuple(primary_instruments(months))
    if case in ("noisy", "outlier"):
        instruments += tuple(extra_instruments(months))
    quotes = []
    for instrument in instruments:
        spread = rng.uniform(0.30, 1.10)
        noise = rng.uniform(-0.70, 0.70) * spread if case in ("noisy", "outlier") else 0.0
        quotes.append(Quote(instrument, model_quote(truth, instrument) + BP * noise, spread))
    if case == "outlier":
        source = quotes[len(quotes) // 2]
        alternative = replace(source.instrument, name="INCONSISTENT-COPY")
        quotes.append(Quote(alternative, source.mid + 12 * BP, 1.6 * source.half_spread_bp))
    return Fixture(Market(layout, tuple(quotes), case), truth, portfolio_for(months, truth))


def ticks_for(market, seed, frames):
    if type(frames) is not int or frames < 1:
        raise ValueError("frames must be positive")
    rng = Random(seed)
    names = tuple(quote.name for quote in market.quotes)
    for sequence in range(1, frames + 1):
        selected = rng.sample(names, min(3, len(names)))
        signed = -1 if sequence % 2 else 1
        shifts = tuple((name, signed * rng.uniform(0.015, 0.09)) for name in selected)
        yield Tick(sequence, shifts)


def permuted(market, seed):
    names = [quote.name for quote in market.quotes]
    Random(seed).shuffle(names)
    return market.ordered(names)

