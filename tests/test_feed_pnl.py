from dataclasses import replace
import unittest

from curveforge.contracts import Fit, QuoteRisk, Snapshot
from curveforge.feed import decode, encode, read_ticks, shifted_market
from curveforge.fixtures import Tick, make_fixture, ticks_for
from curveforge.instruments import portfolio_pv
from curveforge.pnl import explain, market_moves


class FeedTests(unittest.TestCase):
    def setUp(self):
        self.fixture = make_fixture(701, "exact", "small")
        self.market = self.fixture.market
        self.name = self.market.quotes[0].name

    def test_tick_roundtrip_and_seed(self):
        tick, = ticks_for(self.market, 5, 1)
        self.assertEqual(decode(encode(tick)), tick)
        self.assertEqual(list(read_ticks(("", encode(tick)))), [tick])
        self.assertEqual(tuple(ticks_for(self.market, 5, 2)), tuple(ticks_for(self.market, 5, 2)))

    def test_all_shifts_or_none(self):
        invalid = Tick(1, ((self.name, 1), ("unknown", 1)))
        first = self.market.quotes[0].mid
        with self.assertRaisesRegex(ValueError, "unknown"):
            shifted_market(self.market, invalid, 0)
        self.assertEqual(self.market.quotes[0].mid, first)

    def test_duplicate_gap_and_nonfinite(self):
        for tick in (Tick(1, ((self.name, 1), (self.name, 2))),
                     Tick(2, ((self.name, 1),)),
                     Tick(1, ((self.name, float("inf")),))):
            with self.subTest(tick=tick), self.assertRaises(ValueError):
                shifted_market(self.market, tick, 0)
        with self.assertRaisesRegex(ValueError, "Line 2"):
            list(read_ticks(("", '{"sequence":1,"shifts_bp":[[0,1]]}')))

    def test_explain_reconciles_and_does_not_use_future_risk(self):
        market = self.market
        positions = self.fixture.portfolio
        bundle = self.fixture.truth
        pv = portfolio_pv(bundle, positions)
        fit = Fit(bundle, True, 1, 0.0, len(market.quotes))
        prior = Snapshot(0, market, fit, pv)
        shifted = shifted_market(market, Tick(1, ((self.name, 2),)), 0)
        latest = replace(prior, sequence=1, market=shifted)
        values = dict.fromkeys((quote.name for quote in market.quotes), 0)
        values[self.name] = 80
        risk = QuoteRisk(values, pv, "synthetic-test")
        report = explain(prior, latest, positions, risk)
        self.assertAlmostEqual(report.explained, 160)
        self.assertAlmostEqual(report.residual, -160)
        self.assertAlmostEqual(sum(report.by_trade.values()), 0)
        self.assertAlmostEqual(market_moves(market, shifted)[self.name], 2)
        with self.assertRaisesRegex(ValueError, "reconcile"):
            explain(prior, latest, positions, replace(risk, pv=pv + 10))
