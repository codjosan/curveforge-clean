"""Inspectable market, curve, and portfolio reports."""

from dataclasses import asdict
import math

from curveforge.curves import CURVES, interval_forwards
from curveforge.diagnostics import residuals, summary
from curveforge.instruments import BP, annuity, floating_pv, model_quote, position_pv


def curve_table(bundle):
    result = {}
    for name in CURVES:
        curve = bundle.curve(name)
        forwards = interval_forwards(curve)
        result[name] = [
            {"pillar": day.isoformat(), "factor": curve.factor(day),
             "zero_bp": curve.zero(day) / BP,
             "interval_forward_bp": forward / BP}
            for day, forward in zip(curve.pillars, forwards, strict=True)
        ]
    return result


def instrument_detail(bundle, instrument):
    discount = bundle.ois
    first = bundle.curve(instrument.index)
    legs = {}
    for name, periods, projection in (
        ("floating", instrument.floating, first),
        ("fixed", instrument.fixed, None),
        ("other", instrument.other,
         bundle.curve(instrument.other_index) if instrument.other_index else None),
    ):
        cash_flows = []
        for period in periods:
            df = discount.factor(period.pay)
            coupon = (projection.forward(period.start, period.end, period.accrual)
                      if projection is not None else None)
            cash_flows.append({"start": period.start.isoformat(), "end": period.end.isoformat(),
                               "pay": period.pay.isoformat(), "accrual": period.accrual,
                               "discount": df, "forward": coupon,
                               "unit_annuity": df * period.accrual})
        legs[name] = cash_flows
    return {"name": instrument.name, "kind": instrument.kind.value,
            "model_quote": model_quote(bundle, instrument), "legs": legs}


def portfolio_table(bundle, positions):
    values = []
    for position in positions:
        instrument = position.instrument
        values.append({"instrument": instrument.name, "kind": instrument.kind.value,
                       "notional": position.notional, "fixed_quote": position.fixed_quote,
                       "model_quote": model_quote(bundle, instrument),
                       "pv": position_pv(bundle, position)})
    return {"positions": values, "total": math.fsum(row["pv"] for row in values)}


def market_report(market, bundle, positions, include_schedules=False):
    report = {
        "asof": market.layout.asof.isoformat(),
        "label": market.label,
        "statistics": summary(market, bundle),
        "curves": curve_table(bundle),
        "residuals": [asdict(row) for row in residuals(market, bundle)],
        "portfolio": portfolio_table(bundle, positions),
    }
    if include_schedules:
        report["instruments"] = [instrument_detail(bundle, quote.instrument)
                                 for quote in market.quotes]
    return report


def leg_reconciliation(bundle, instrument):
    """Independent audit totals for a two-leg swap."""
    if not instrument.fixed and not instrument.other:
        raise ValueError("Reconciliation requires a two-leg instrument")
    first = floating_pv(bundle.ois, bundle.curve(instrument.index), instrument.floating)
    other_pv = 0.0
    if instrument.other:
        other_pv = floating_pv(bundle.ois, bundle.curve(instrument.other_index), instrument.other)
    rate_leg = annuity(bundle.ois, instrument.other or instrument.fixed)
    quote = model_quote(bundle, instrument)
    return {"first_leg_pv": first, "other_leg_pv": other_pv, "annuity": rate_leg,
            "par_residual": first - other_pv - quote * rate_leg}
