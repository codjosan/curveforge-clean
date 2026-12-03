"""Slow finite-difference oracle for interior solutions and timing comparisons."""

from dataclasses import replace
import math

from curveforge.contracts import Fit, Settings
from curveforge.diagnostics import forward_bound_violations, loss_value, penalty_residuals
from curveforge.instruments import BP, model_quote
from curveforge.numerics import central_jacobian, dot, infinity_norm, solve, transpose


def normal_system(jacobian, residual, quote_count, settings):
    influence = []
    curvature = []
    for index, value in enumerate(residual):
        clipped = (settings.loss == "huber" and index < quote_count
                   and abs(value) > settings.huber_cutoff)
        influence.append(math.copysign(settings.huber_cutoff, value) if clipped else value)
        curvature.append(0.0 if clipped else 1.0)
    columns = transpose(jacobian)
    gradient = tuple(dot(column, influence) for column in columns)
    normal = tuple(tuple(math.fsum(x * y * weight
                                   for x, y, weight in zip(left, right, curvature, strict=True))
                         for right in columns) for left in columns)
    return normal, gradient


def calibrate(market, settings=Settings(), initial=None):
    """Report failure if the unconstrained solution violates a forward bound."""
    layout = market.layout
    point = layout.flat_start(0.02) if initial is None else tuple(initial)
    evaluations = 0
    if settings.loss == 'huber' and initial is None:
        warm = calibrate(market, replace(settings, loss='linear'))
        point = layout.pack(warm.bundle)
        evaluations = warm.quote_evaluations
    quote_count = len(market.quotes)

    def residual_vector(parameters):
        nonlocal evaluations
        bundle = layout.unpack(parameters)
        evaluations += quote_count
        return tuple(
            (model_quote(bundle, quote.instrument) - quote.mid) / (BP * quote.half_spread_bp)
            for quote in market.quotes
        ) + penalty_residuals(bundle, settings)

    def loss(vector):
        return (math.fsum(loss_value(value, settings) for value in vector[:quote_count])
                + 0.5 * dot(vector[quote_count:], vector[quote_count:]))

    residual = residual_vector(point)
    cost = loss(residual)
    damping = 1e-5
    converged = False
    for iteration in range(1, settings.max_iterations + 1):
        jacobian = central_jacobian(residual_vector, point, 1e-6)
        normal, gradient = normal_system(jacobian, residual, quote_count, settings)
        if infinity_norm(gradient) < 2e-5:
            converged = True
            break
        diagonal = tuple(max(1.0, dot(column, column)) for column in transpose(jacobian))
        accepted = False
        for _ in range(18):
            regularized = tuple(tuple(
                value + damping * diagonal[i] if i == j else value
                for j, value in enumerate(row)
            ) for i, row in enumerate(normal))
            try:
                correction = solve(regularized, tuple(-value for value in gradient))
                trial = tuple(value + shift for value, shift in zip(point, correction, strict=True))
                trial_residual = residual_vector(trial)
                trial_cost = loss(trial_residual)
            except (OverflowError, ValueError):
                damping *= 10
                continue
            if trial_cost < cost:
                improvement = cost - trial_cost
                point, residual, cost = trial, trial_residual, trial_cost
                damping = max(1e-12, damping / 4)
                accepted = True
                if improvement <= 1e-12 * (1 + cost) and infinity_norm(correction) < 1e-8:
                    converged = True
                break
            damping *= 10
        if converged or not accepted:
            if not accepted and infinity_norm(gradient) < 2e-4:
                converged = True
            break
    bundle = layout.unpack(point)
    return Fit(bundle, converged and not forward_bound_violations(bundle, settings),
               iteration, cost, evaluations)

