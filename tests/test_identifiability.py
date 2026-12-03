import unittest

from curveforge.diagnostics import numerical_quote_jacobian
from curveforge.fixtures import make_fixture
from curveforge.identifiability import pivoted_rank, weighted_jacobian


class IdentifiabilityTests(unittest.TestCase):
    def test_redundant_columns_detected(self):
        matrix = ((1, 2, 0), (2, 4, 1), (3, 6, 0))
        report = pivoted_rank(matrix)
        self.assertEqual(report.rank, 2)
        self.assertEqual(report.column_order[0], 1)
        self.assertEqual(report.column_order[-1], 0)

    def test_zero_matrix_has_no_pivots(self):
        report = pivoted_rank(((0, 0), (0, 0)))
        self.assertEqual(report.rank, 0)
        self.assertEqual(report.relative_last_pivot, 0)

    def test_default_small_fixture_is_identifiable(self):
        fixture = make_fixture(701, "exact", "small")
        market = fixture.market
        jacobian = numerical_quote_jacobian(market, market.layout.pack(fixture.truth))
        report = pivoted_rank(weighted_jacobian(jacobian, market))
        self.assertEqual(report.rank, market.layout.size)
        self.assertGreater(report.relative_last_pivot, 0)
