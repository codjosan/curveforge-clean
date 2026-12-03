"""Explicit synthetic calendar and cash-flow schedule conventions."""

from calendar import monthrange
from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum


class Roll(str, Enum):
    FOLLOWING = "following"
    MODIFIED = "modified-following"
    PRECEDING = "preceding"
    NONE = "none"


class Count(str, Enum):
    ACT360 = "act/360"
    ACT365 = "act/365"


@dataclass(frozen=True)
class Calendar:
    holidays: frozenset[date] = frozenset()

    def is_business_day(self, day):
        return day.weekday() < 5 and day not in self.holidays

    def adjust(self, day, convention=Roll.MODIFIED):
        if convention == Roll.NONE or self.is_business_day(day):
            return day
        if convention == Roll.PRECEDING:
            return self._walk(day, -1)
        if convention in (Roll.FOLLOWING, Roll.MODIFIED):
            following = self._walk(day, 1)
            if convention == Roll.MODIFIED and following.month != day.month:
                return self._walk(day, -1)
            return following
        raise ValueError(f"Unknown business-day convention {convention}")

    def _walk(self, day, direction):
        while not self.is_business_day(day):
            day += timedelta(days=direction)
        return day

    def advance(self, day, business_days):
        if type(business_days) is not int:
            raise ValueError("Business-day offsets must be integers")
        if business_days == 0:
            return self.adjust(day, Roll.FOLLOWING)
        direction = 1 if business_days > 0 else -1
        for _ in range(abs(business_days)):
            day = self._walk(day + timedelta(days=direction), direction)
        return day


def add_months(day, months, end_of_month=False):
    index = day.year * 12 + day.month - 1 + months
    year, base_month = divmod(index, 12)
    month = base_month + 1
    last_target = monthrange(year, month)[1]
    at_month_end = day.day == monthrange(day.year, day.month)[1]
    target = last_target if end_of_month and at_month_end else min(day.day, last_target)
    return date(year, month, target)


def year_fraction(start, end, basis):
    if basis == Count.ACT360:
        return (end - start).days / 360
    if basis == Count.ACT365:
        return (end - start).days / 365
    raise ValueError(f"Unknown day count {basis}")


@dataclass(frozen=True)
class Period:
    start: date
    end: date
    pay: date
    accrual: float


def schedule(start, end, months, calendar, basis=Count.ACT360, pay_lag=0,
             end_of_month=False, front_stub=False):
    """Generate from original anchors, with at most one short stub."""
    if end <= start or type(months) is not int or months < 1:
        raise ValueError("Schedule requires increasing dates and a positive frequency")
    if type(pay_lag) is not int or pay_lag < 0:
        raise ValueError("Payment lag must be a nonnegative integer")
    if front_stub:
        boundaries = [end]
        step = 1
        while (boundary := add_months(end, -months * step, end_of_month)) > start:
            boundaries.append(boundary)
            step += 1
        boundaries.append(start)
        boundaries.reverse()
    else:
        boundaries = [start]
        step = 1
        while (boundary := add_months(start, months * step, end_of_month)) < end:
            boundaries.append(boundary)
            step += 1
        boundaries.append(end)
    adjusted = [calendar.adjust(boundary) for boundary in boundaries]
    periods = []
    for left, right in zip(adjusted, adjusted[1:]):
        if right <= left:
            raise ValueError("Rolled dates collapsed a period")
        periods.append(Period(left, right, calendar.advance(right, pay_lag),
                              year_fraction(left, right, basis)))
    return tuple(periods)


def teaching_calendar(start_year, end_year):
    """Fixed illustrative holidays, including observed weekend dates."""
    holidays = set()
    for year in range(start_year, end_year + 1):
        for month, day in ((1, 1), (7, 4), (12, 25), (12, 26)):
            holiday = date(year, month, day)
            while holiday.weekday() >= 5 or holiday in holidays:
                holiday += timedelta(days=1)
            holidays.add(holiday)
    return Calendar(frozenset(holidays))
