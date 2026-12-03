"""Immutable log-factor curves and parameter layout."""

from bisect import bisect_right
from dataclasses import dataclass
import math

from curveforge.dates import Count, year_fraction


CURVES = ("OIS", "TERM3M", "TERM6M")
LOG_BOUND = 20.0


@dataclass(frozen=True)
class Curve:
    asof: object
    pillars: tuple
    logs: tuple[float, ...]

    def __post_init__(self):
        if not self.pillars or len(self.pillars) != len(self.logs):
            raise ValueError("Every pillar needs one log factor")
        if any(right <= left for left, right in zip((self.asof,) + self.pillars,
                                                   self.pillars)):
            raise ValueError("Pillars must be strictly increasing")
        if any(not math.isfinite(value) or abs(value) > LOG_BOUND for value in self.logs):
            raise ValueError("Invalid curve log factor")

    def weights(self, day):
        """Sparse derivative of interpolated log factor with respect to pillars."""
        if day < self.asof:
            raise ValueError("Cannot query dates before asof")
        if day == self.asof:
            return ()
        position = bisect_right(self.pillars, day)
        if position == 0:
            return ((0, (day - self.asof).days / (self.pillars[0] - self.asof).days),)
        if position == len(self.pillars):
            if len(self.pillars) == 1:
                return ((0, (day - self.asof).days / (self.pillars[0] - self.asof).days),)
            position -= 1
        left, right = position - 1, position
        weight = (day - self.pillars[left]).days / (self.pillars[right] - self.pillars[left]).days
        return ((left, 1 - weight), (right, weight))

    def log_factor(self, day):
        return math.fsum(self.logs[index] * weight for index, weight in self.weights(day))

    def factor(self, day):
        return math.exp(self.log_factor(day))

    def forward(self, start, end, accrual):
        if end <= start or accrual <= 0:
            raise ValueError("Forward interval must be positive")
        return math.expm1(self.log_factor(start) - self.log_factor(end)) / accrual

    def zero(self, day):
        if day == self.asof:
            raise ValueError("Zero rate undefined at asof")
        return -self.log_factor(day) / year_fraction(self.asof, day, Count.ACT365)


@dataclass(frozen=True)
class Bundle:
    ois: Curve
    term3m: Curve
    term6m: Curve

    def curve(self, name):
        if name == "OIS":
            return self.ois
        if name == "TERM3M":
            return self.term3m
        if name == "TERM6M":
            return self.term6m
        raise ValueError(f"Unknown curve {name}")


@dataclass(frozen=True)
class Layout:
    asof: object
    grids: tuple[tuple, ...]

    def __post_init__(self):
        if len(self.grids) != len(CURVES):
            raise ValueError("Layout requires three grids")
        self.flat_start(0.0)

    @property
    def size(self):
        return sum(len(grid) for grid in self.grids)

    def unpack(self, parameters):
        parameters = tuple(parameters)
        if len(parameters) != self.size:
            raise ValueError("Parameter count does not match layout")
        curves = []
        offset = 0
        for grid in self.grids:
            stop = offset + len(grid)
            curves.append(Curve(self.asof, grid, parameters[offset:stop]))
            offset = stop
        return Bundle(*curves)

    def pack(self, bundle):
        values = []
        for name, grid in zip(CURVES, self.grids, strict=True):
            curve = bundle.curve(name)
            if curve.asof != self.asof or curve.pillars != grid:
                raise ValueError("Bundle has a different layout")
            values.extend(curve.logs)
        return tuple(values)

    def flat_start(self, zero):
        values = tuple(-zero * year_fraction(self.asof, day, Count.ACT365)
                       for grid in self.grids for day in grid)
        self.unpack(values)
        return values


def interval_forwards(curve):
    dates = (curve.asof,) + curve.pillars
    return tuple(-(curve.log_factor(right) - curve.log_factor(left))
                 / year_fraction(left, right, Count.ACT365)
                 for left, right in zip(dates, dates[1:]))
