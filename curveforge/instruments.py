"""Pricing oracle for synthetic OIS, IRS, FRA, and tenor basis quotes."""

from dataclasses import dataclass, replace
from datetime import date
from enum import Enum
import math

from curveforge.curves import CURVES
from curveforge.dates import Period


BP = 1e-4


class Kind(str, Enum):
    DEPOSIT = "deposit"
    FRA = "fra"
    OIS = "ois"
    IRS = "irs"
    BASIS = "basis"


@dataclass(frozen=True)
class Instrument:
    name: str
    kind: Kind
    index: str
    floating: tuple[Period, ...]
    fixed: tuple[Period, ...] = ()
    other_index: str | None = None
    other: tuple[Period, ...] = ()

    @property
    def maturity(self):
        periods = self.floating + self.fixed + self.other
        return max(period.end for period in periods)


@dataclass(frozen=True)
class Quote:
    instrument: Instrument
    mid: float
    half_spread_bp: float

    @property
    def name(self):
        return self.instrument.name

    def bumped(self, shift_bp):
        return replace(self, mid=self.mid + BP * shift_bp)


@dataclass(frozen=True)
class Market:
    layout: object
    quotes: tuple[Quote, ...]
    label: str = ""

    def __post_init__(self):
        if not self.quotes:
            raise ValueError("Market needs quotes")
        names = set()
        for quote in self.quotes:
            if not quote.name or quote.name in names:
                raise ValueError("Market quote names must be nonempty and unique")
            if not math.isfinite(quote.mid):
                raise ValueError("Nonfinite quote")
            if not math.isfinite(quote.half_spread_bp) or quote.half_spread_bp <= 0:
                raise ValueError("Quote uncertainty must be positive and finite")
            validate_instrument(quote.instrument, self.layout.asof)
            names.add(quote.name)

    def bump(self, name, shift_bp):
        if not math.isfinite(shift_bp):
            raise ValueError("Bump must be finite")
        if name not in {quote.name for quote in self.quotes}:
            raise ValueError(f"Unknown quote {name}")
        return replace(self, quotes=tuple(quote.bumped(shift_bp) if quote.name == name else quote
                                          for quote in self.quotes))

    def ordered(self, names):
        lookup = {quote.name: quote for quote in self.quotes}
        names = tuple(names)
        if len(names) != len(lookup) or set(names) != lookup.keys():
            raise ValueError("Quote reordering must be a permutation")
        return replace(self, quotes=tuple(lookup[name] for name in names))


def validate_instrument(instrument, asof):
    if instrument.index not in CURVES or not instrument.floating:
        raise ValueError("Instrument needs a projection curve and floating periods")
    if instrument.kind in (Kind.DEPOSIT, Kind.FRA):
        if len(instrument.floating) != 1:
            raise ValueError("A deposit or FRA has one period")
    elif instrument.kind in (Kind.OIS, Kind.IRS):
        if not instrument.fixed:
            raise ValueError("A swap needs a fixed leg")
    elif instrument.kind == Kind.BASIS:
        if instrument.other_index not in CURVES or not instrument.other:
            raise ValueError("A basis swap needs a second projection curve and leg")
    else:
        raise ValueError("Unknown instrument kind")
    for leg in (instrument.floating, instrument.fixed, instrument.other):
        for period in leg:
            if not asof <= period.start < period.end <= period.pay:
                raise ValueError("Invalid coupon dates")
            if not math.isfinite(period.accrual) or period.accrual <= 0:
                raise ValueError("Invalid coupon accrual")
        if any(left.end != right.start for left, right in zip(leg, leg[1:])):
            raise ValueError("Leg periods must be contiguous")


def annuity(discount, periods):
    return math.fsum(discount.factor(period.pay) * period.accrual for period in periods)


def floating_pv(discount, projection, periods):
    return math.fsum(discount.factor(period.pay)
                     * math.expm1(projection.log_factor(period.start)
                                  - projection.log_factor(period.end))
                     for period in periods)


def model_quote(bundle, instrument):
    """Quote in decimal rate units. Basis spread is paid on other leg."""
    projection = bundle.curve(instrument.index)
    floating = instrument.floating
    if instrument.kind in (Kind.DEPOSIT, Kind.FRA):
        period = floating[0]
        return projection.forward(period.start, period.end, period.accrual)
    value = floating_pv(bundle.ois, projection, floating)
    if instrument.kind in (Kind.OIS, Kind.IRS):
        return value / annuity(bundle.ois, instrument.fixed)
    other = floating_pv(bundle.ois, bundle.curve(instrument.other_index), instrument.other)
    return (value - other) / annuity(bundle.ois, instrument.other)


@dataclass(frozen=True)
class Position:
    instrument: Instrument
    fixed_quote: float
    notional: float


def position_pv(bundle, position):
    """Receive first floating leg and pay fixed or second floating plus spread."""
    instrument = position.instrument
    if instrument.kind in (Kind.DEPOSIT, Kind.FRA):
        periods = instrument.floating
    elif instrument.kind == Kind.BASIS:
        periods = instrument.other
    else:
        periods = instrument.fixed
    return (position.notional * annuity(bundle.ois, periods)
            * (model_quote(bundle, instrument) - position.fixed_quote))


def portfolio_pv(bundle, positions):
    return math.fsum(position_pv(bundle, position) for position in positions)
