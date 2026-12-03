"""Independent objective, residuals, numerical Jacobian and bump oracle."""

from dataclasses import dataclass
import math

from curveforge.curves import CURVES, interval_forwards
from curveforge.instruments import BP, model_quote, portfolio_pv
from curveforge.numerics import central_jacobian


@dataclass(frozen=True)
class Residual:
    name: str
    target: float
    predicted: float
    error_bp: float
    normalized: float


def residuals(market, bundle):
    records = []
    for quote in market.quotes:
        predicted = model_quote(bundle, quote.instrument)
        error_bp = (predicted - quote.mid) / BP
        records.append(Residual(quote.name, quote.mid, predicted, error_bp,
                                error_bp / quote.half_spread_bp))
    return tuple(records)


def loss_value(value, settings):
    absolute = abs(value)
    if settings.loss == "linear" or absolute <= settings.huber_cutoff:
        return 0.5 * value * value
    threshold = settings.huber_cutoff
    return threshold * (absolute - 0.5 * threshold)


def penalty_residuals(bundle, settings):
    if not settings.smoothness:
        return ()
    multiplier = math.sqrt(settings.smoothness) / 0.01
    result = []
    for name in CURVES:
        forwards = interval_forwards(bundle.curve(name))
        result.extend(multiplier * (right - left)
                      for left, right in zip(forwards, forwards[1:]))
    return tuple(result)


def objective_value(market, bundle, settings):
    quote_loss = math.fsum(loss_value(row.normalized, settings)
                           for row in residuals(market, bundle))
    smooth_loss = math.fsum(value ** 2 for value in penalty_residuals(bundle, settings)) / 2
    return quote_loss + smooth_loss


def numerical_quote_jacobian(market, parameters, step=1e-6):
    def evaluate(point):
        bundle = market.layout.unpack(point)
        return tuple(model_quote(bundle, quote.instrument) for quote in market.quotes)

    return central_jacobian(evaluate, parameters, step)


def central_quote_risk(calibrate, market, fit, positions, settings, step_bp=0.05, names=None):
    if not math.isfinite(step_bp) or step_bp <= 0:
        raise ValueError("Quote risk step must be positive")
    initial = market.layout.pack(fit.bundle)
    positions = tuple(positions)
    names = tuple(quote.name for quote in market.quotes) if names is None else tuple(names)
    result = {}
    for name in names:
        high = calibrate(market.bump(name, step_bp), settings, initial)
        low = calibrate(market.bump(name, -step_bp), settings, initial)
        if not high.converged or not low.converged:
            raise ValueError(f"Bump calibration failed for {name}")
        result[name] = (portfolio_pv(high.bundle, positions) - portfolio_pv(low.bundle, positions)
                        ) / (2 * step_bp)
    return result


def forward_bound_violations(bundle, settings, tolerance=1e-9):
    violations = []
    for name in CURVES:
        for index, rate in enumerate(interval_forwards(bundle.curve(name))):
            if not settings.min_forward - tolerance <= rate <= settings.max_forward + tolerance:
                violations.append((name, index, rate))
    return tuple(violations)


def summary(market, bundle):
    records = residuals(market, bundle)
    return {
        "quote_count": len(records),
        "max_error_bp": max(abs(row.error_bp) for row in records),
        "rmse_bp": math.sqrt(math.fsum(row.error_bp ** 2 for row in records) / len(records)),
        "by_curve": {
            name: tuple(interval_forwards(bundle.curve(name)))
            for name in CURVES
        },
    }
