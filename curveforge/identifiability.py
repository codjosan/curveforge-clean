"""Pivoted QR-style diagnostic for weak and redundant quote directions."""

from dataclasses import dataclass
import math

from curveforge.numerics import dot, transpose


@dataclass(frozen=True)
class RankDiagnostic:
    rank: int
    column_order: tuple[int, ...]
    pivots: tuple[float, ...]
    relative_last_pivot: float


def pivoted_rank(jacobian, relative_tolerance=1e-10):
    """Estimate rank by reorthogonalized modified Gram-Schmidt with pivoting.

    Inputs should be scaled in the coordinate system being diagnosed. The
    pivot ratio is a diagnostic and is not a singular-value condition number.
    """
    rows = tuple(tuple(row) for row in jacobian)
    if not rows or not rows[0] or not 0 < relative_tolerance < 1:
        raise ValueError("Expected nonempty matrix and relative tolerance in (0,1)")
    if any(len(row) != len(rows[0]) or any(not math.isfinite(x) for x in row)
           for row in rows):
        raise ValueError("Invalid Jacobian matrix")
    columns = dict(enumerate(transpose(rows)))
    norms = {index: dot(column, column) for index, column in columns.items()}
    order = []
    pivots = []
    first = math.sqrt(max(norms.values()))
    while columns:
        chosen = max(columns, key=lambda index: (norms[index], -index))
        norm = math.sqrt(norms[chosen])
        if norm <= relative_tolerance * first:
            break
        order.append(chosen)
        pivots.append(norm)
        basis = tuple(value / norm for value in columns.pop(chosen))
        for index, column in columns.items():
            projection = dot(column, basis)
            remainder = tuple(x - projection * y for x, y in zip(column, basis, strict=True))
            correction = dot(remainder, basis)
            final = tuple(x - correction * y for x, y in zip(remainder, basis, strict=True))
            columns[index] = final
            norms[index] = dot(final, final)
    relative = pivots[-1] / first if pivots else 0.0
    return RankDiagnostic(len(pivots), tuple(order) + tuple(sorted(columns)),
                          tuple(pivots), relative)


def weighted_jacobian(jacobian, market):
    """Scale quote rows by their stated uncertainty; keep parameter columns."""
    return tuple(tuple(value / (1e-4 * quote.half_spread_bp) for value in row)
                 for row, quote in zip(jacobian, market.quotes, strict=True))
