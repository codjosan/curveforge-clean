from datetime import date
import math
import unittest

from curveforge.curves import Curve, Layout, interval_forwards
from curveforge.dates import Calendar, Count, Roll, add_months, schedule, year_fraction


class DatesTests(unittest.TestCase):
    def test_modified_following_stays_in_month(self):
        day = date(2024, 8, 31)
        calendar = Calendar()
        self.assertEqual(calendar.adjust(day, Roll.MODIFIED), date(2024, 8, 30))
        self.assertEqual(calendar.adjust(day, Roll.FOLLOWING), date(2024, 9, 2))
        self.assertEqual(calendar.adjust(day, Roll.NONE), day)

    def test_advance_across_holiday_and_weekend(self):
        calendar = Calendar(frozenset({date(2024, 12, 25), date(2024, 12, 26)}))
        self.assertEqual(calendar.advance(date(2024, 12, 24), 2), date(2024, 12, 30))
        self.assertEqual(calendar.advance(date(2024, 12, 30), -2), date(2024, 12, 24))

    def test_anchor_prevents_month_drift(self):
        start, end = date(2024, 1, 31), date(2024, 4, 30)
        periods = schedule(start, end, 1, Calendar(), end_of_month=True)
        self.assertEqual(periods[0].end, date(2024, 2, 29))
        self.assertEqual(periods[-1].start, date(2024, 3, 29))
        self.assertEqual(add_months(date(2024, 2, 29), 1, True), date(2024, 3, 31))

    def test_front_stub_and_payment_lag(self):
        start, end = date(2024, 2, 6), date(2024, 8, 30)
        periods = schedule(start, end, 3, Calendar(), pay_lag=2, front_stub=True)
        self.assertEqual(periods[0].end, date(2024, 2, 29))
        self.assertEqual(periods[-1].pay, date(2024, 9, 3))
        self.assertAlmostEqual(periods[0].accrual, 23 / 360)

    def test_daycounts(self):
        left, right = date(2024, 1, 1), date(2025, 1, 1)
        self.assertAlmostEqual(year_fraction(left, right, Count.ACT360), 366 / 360)
        self.assertAlmostEqual(year_fraction(left, right, Count.ACT365), 366 / 365)

    def test_invalid_schedule_inputs(self):
        start, end = date(2024, 2, 6), date(2024, 8, 30)
        with self.assertRaises(ValueError):
            schedule(end, start, 3, Calendar())
        with self.assertRaises(ValueError):
            schedule(start, end, 0, Calendar())


class CurveTests(unittest.TestCase):
    def setUp(self):
        self.asof = date(2025, 1, 1)
        self.first = date(2026, 1, 1)
        self.second = date(2027, 1, 1)
        self.curve = Curve(self.asof, (self.first, self.second), (-0.02, -0.05))

    def test_anchor_interpolation_and_flat_forward_extrapolation(self):
        self.assertEqual(self.curve.factor(self.asof), 1)
        self.assertEqual(self.curve.log_factor(self.second), -0.05)
        self.assertAlmostEqual(self.curve.log_factor(date(2028, 1, 1)), -0.08)
        self.assertAlmostEqual(self.curve.log_factor(date(2026, 7, 1)),
                               -0.02 - 0.03 * 181 / 365)

    def test_negative_rates_allow_factors_above_one(self):
        curve = Curve(self.asof, (self.first,), (0.02,))
        self.assertGreater(curve.factor(self.first), 1)
        self.assertAlmostEqual(curve.forward(self.asof, self.first, 1), math.expm1(-0.02))
        self.assertAlmostEqual(interval_forwards(curve)[0], -0.02)

    def test_layout_round_trip_and_invalid_inputs(self):
        layout = Layout(self.asof, ((self.first,), (self.first,), (self.second,)))
        point = layout.flat_start(0.03)
        self.assertEqual(layout.pack(layout.unpack(point)), point)
        with self.assertRaises(ValueError):
            layout.unpack(point[:-1])
        with self.assertRaises(ValueError):
            Curve(self.asof, (self.second, self.first), (0, 0))
        with self.assertRaises(ValueError):
            self.curve.factor(date(2024, 12, 31))
