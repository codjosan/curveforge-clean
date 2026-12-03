from dataclasses import replace
import math
import unittest

from curveforge import reference
from curveforge.contracts import Settings
from curveforge.diagnostics import (
    forward_bound_violations, numerical_quote_jacobian, objective_value, summary,
)
from curveforge.fixtures import MARKET_CASES, make_fixture, permuted
from curveforge.instruments import BP, Kind, model_quote, portfolio_pv, position_pv
from curveforge.reports import curve_table, instrument_detail, leg_reconciliation, portfolio_table


class MarketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exact = make_fixture(701, "exact", "small")

    def test_full_fixture_covers_three_coupled_curves(self):
        fixture = make_fixture(71)
        market = fixture.market
        self.assertEqual(market.layout.size, len(market.quotes))
        self.assertEqual(market.layout.size, 33)
        kinds = {quote.instrument.kind for quote in market.quotes}
        self.assertEqual(kinds, set(Kind))
        self.assertTrue(any(quote.instrument.kind == Kind.BASIS for quote in market.quotes))

    def test_reproducibility_and_relationships(self):
        for case in MARKET_CASES:
            with self.subTest(case=case):
                fixture = make_fixture(17, case, "small")
                self.assertEqual(fixture, make_fixture(17, case, "small"))
                self.assertNotEqual(fixture, make_fixture(18, case, "small"))
                residual = summary(fixture.market, fixture.truth)["max_error_bp"]
                if case in ("exact", "negative", "inverted"):
                    self.assertEqual(residual, 0)
                elif case == "noisy":
                    self.assertLess(residual, 1)
                else:
                    self.assertGreater(residual, 11)

    def test_negative_discount_forward(self):
        fixture = make_fixture(701, "negative", "small")
        self.assertGreater(fixture.truth.ois.factor(fixture.truth.ois.pillars[0]), 1)

    def test_market_bump_isolated_from_source(self):
        market = self.exact.market
        name = market.quotes[0].name
        changed = market.bump(name, 2.0)
        self.assertAlmostEqual(changed.quotes[0].mid - market.quotes[0].mid, 2 * BP)
        self.assertEqual(changed.quotes[1:], market.quotes[1:])
        self.assertEqual(set(quote.name for quote in permuted(market, 9).quotes),
                         {quote.name for quote in market.quotes})

    def test_par_pricing_and_signed_portfolio(self):
        bundle = self.exact.truth
        for position in self.exact.portfolio:
            at_par = replace(position, fixed_quote=model_quote(bundle, position.instrument))
            self.assertEqual(position_pv(bundle, at_par), 0)
            self.assertAlmostEqual(position_pv(bundle, position),
                                   -position_pv(bundle, replace(position, notional=-position.notional)))
        report = portfolio_table(bundle, self.exact.portfolio)
        self.assertAlmostEqual(report["total"], portfolio_pv(bundle, self.exact.portfolio))
        self.assertEqual(len(curve_table(bundle)["TERM3M"]), 6)

    def test_cash_flow_schedule_report_reconciles(self):
        bundle = self.exact.truth
        instrument = next(quote.instrument for quote in self.exact.market.quotes
                          if quote.instrument.kind == Kind.BASIS)
        diagnostics = leg_reconciliation(bundle, instrument)
        self.assertAlmostEqual(diagnostics["par_residual"], 0)
        report = instrument_detail(bundle, instrument)
        self.assertAlmostEqual(math.fsum(row["unit_annuity"] for row in report["legs"]["other"]),
                               diagnostics["annuity"])

    def test_reference_reprices_exact_market(self):
        market = self.exact.market
        fitted = reference.calibrate(market)
        self.assertTrue(fitted.converged)
        self.assertLess(summary(market, fitted.bundle)["max_error_bp"], 1e-6)

    def test_reference_improves_noisy_and_robust_objective(self):
        for case, loss in (("noisy", "linear"), ("outlier", "huber")):
            with self.subTest(case=case):
                market = make_fixture(701, case, "small").market
                settings = Settings(loss=loss, smoothness=8)
                flat = market.layout.unpack(market.layout.flat_start(0.02))
                fit = reference.calibrate(market, settings)
                self.assertTrue(fit.converged)
                self.assertLess(fit.objective, objective_value(market, flat, settings))
                self.assertAlmostEqual(fit.objective, objective_value(market, fit.bundle, settings))

    def test_bound_oracle_identifies_active_case(self):
        fixture = make_fixture(701, "inverted", "small")
        settings = Settings(max_forward=0.04)
        violations = forward_bound_violations(fixture.truth, settings)
        self.assertTrue(violations)
        self.assertTrue(all(value > 0.04 for _, _, value in violations))

    def test_numerical_jacobian_captures_cross_curve_risk(self):
        market = self.exact.market
        jacobian = numerical_quote_jacobian(market, market.layout.pack(self.exact.truth))
        basis = next(row for row, quote in zip(jacobian, market.quotes)
                     if quote.instrument.kind == Kind.BASIS)
        grid = len(market.layout.grids[0])
        self.assertTrue(any(abs(term) > 1e-5 for term in basis[:grid]))
        self.assertTrue(any(abs(term) > 1e-5 for term in basis[grid:2 * grid]))
        self.assertTrue(any(abs(term) > 1e-5 for term in basis[2 * grid:]))
