import unittest

from curveforge.numerics import bracketed_root, central_jacobian, solve, weighted_system


class NumericTests(unittest.TestCase):
    def test_pivoting(self):
        result = solve(((0, 2), (1, 3)), (8, 18))
        self.assertEqual(result, (6, 4))

    def test_singular_matrix(self):
        with self.assertRaisesRegex(ValueError, "Singular"):
            solve(((1, 2), (2, 4)), (3, 6))

    def test_jacobian_axes(self):
        def function(point):
            x, y = point
            return x * x + 2 * y, x * y

        first, second = central_jacobian(function, (2, 3))
        for row, expected in ((first, (4, 2)), (second, (3, 2))):
            for value, target in zip(row, expected, strict=True):
                self.assertAlmostEqual(value, target)

    def test_normal_system(self):
        normal, gradient = weighted_system(((1, 2), (2, 3)), (2, 1))
        self.assertEqual(normal, ((5, 8), (8, 13)))
        self.assertEqual(gradient, (4, 7))

    def test_scalar_reference(self):
        self.assertAlmostEqual(bracketed_root(lambda x: x * x - 2, 0, 3), 2 ** 0.5)
        with self.assertRaises(ValueError):
            bracketed_root(lambda x: x * x + 1, -1, 1)
