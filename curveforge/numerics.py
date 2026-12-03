"""Small dense linear algebra for independent starter diagnostics."""

import math


def dot(left, right):
    return math.fsum(x * y for x, y in zip(left, right, strict=True))


def transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def solve(matrix, rhs, tolerance=1e-13):
    """Solve a dense square system using scaled partial pivoting."""
    n = len(rhs)
    if not n or len(matrix) != n or any(len(row) != n for row in matrix):
        raise ValueError("Expected a nonempty square system")
    rows = [list(row) + [value] for row, value in zip(matrix, rhs, strict=True)]
    scale = [max(abs(x) for x in row) for row in matrix]
    for column in range(n):
        def score(index):
            return abs(rows[index][column]) / scale[index] if scale[index] else 0.0

        pivot = max(range(column, n), key=score)
        if score(pivot) <= tolerance:
            raise ValueError("Singular or ill-conditioned system")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale[column], scale[pivot] = scale[pivot], scale[column]
        for target in range(column + 1, n):
            multiplier = rows[target][column] / rows[column][column]
            rows[target][column] = 0.0
            for index in range(column + 1, n + 1):
                rows[target][index] -= multiplier * rows[column][index]
    solution = [0.0] * n
    for row in reversed(range(n)):
        remainder = dot(rows[row][row + 1:n], solution[row + 1:n])
        solution[row] = (rows[row][-1] - remainder) / rows[row][row]
    return tuple(solution)


def central_jacobian(function, point, relative_step=1e-5):
    if not math.isfinite(relative_step) or relative_step <= 0:
        raise ValueError("Step must be positive and finite")
    point = tuple(point)
    columns = []
    for index, value in enumerate(point):
        step = relative_step * max(1.0, abs(value))
        plus = list(point)
        minus = list(point)
        plus[index] += step
        minus[index] -= step
        high = function(tuple(plus))
        low = function(tuple(minus))
        denominator = plus[index] - minus[index]
        columns.append(tuple((a - b) / denominator for a, b in zip(high, low, strict=True)))
    return transpose(columns)


def weighted_system(jacobian, residuals):
    columns = transpose(jacobian)
    return (tuple(tuple(dot(left, right) for right in columns) for left in columns),
            tuple(dot(column, residuals) for column in columns))


def objective(residuals):
    return 0.5 * dot(residuals, residuals)


def infinity_norm(values):
    return max((abs(value) for value in values), default=0.0)


def bracketed_root(function, left, right, tolerance=1e-12, iterations=100):
    """Deterministic bisection for small scalar sanity checks."""
    if not left < right or tolerance <= 0:
        raise ValueError("Invalid root bracket")
    low, high = function(left), function(right)
    if low == 0:
        return left
    if high == 0:
        return right
    if (low < 0) == (high < 0):
        raise ValueError("Root is not bracketed")
    for _ in range(iterations):
        middle = left + (right - left) / 2
        current = function(middle)
        if abs(current) <= tolerance or right - left <= tolerance:
            return middle
        if (current < 0) == (low < 0):
            left, low = middle, current
        else:
            right = middle
    raise ValueError("Bisection did not converge")
