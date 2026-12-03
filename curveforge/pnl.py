"""Portfolio PV explain from consecutive quote-space calibration snapshots."""

from dataclasses import dataclass
import math

from curveforge.instruments import BP, portfolio_pv, position_pv


@dataclass(frozen=True)
class Explain:
    prior_pv: float
    latest_pv: float
    explained: float
    residual: float
    by_quote: dict[str, float]
    by_trade: dict[str, float]


def market_moves(prior, latest):
    if prior.layout != latest.layout:
        raise ValueError("PV explain requires the same layout")
    first = {quote.name: quote for quote in prior.quotes}
    second = {quote.name: quote for quote in latest.quotes}
    if first.keys() != second.keys():
        raise ValueError("Quote universes differ")
    moves = {}
    for name in sorted(first):
        if first[name].instrument != second[name].instrument:
            raise ValueError("Instrument definition changed")
        moves[name] = (second[name].mid - first[name].mid) / BP
    return moves


def explain(prior, latest, positions, quote_risk):
    """Use previous quote risk so the predicted P&L is available before the new fit."""
    positions = tuple(positions)
    moves = market_moves(prior.market, latest.market)
    if quote_risk.values.keys() != moves.keys():
        raise ValueError("Quote risk does not match the market")
    previous = portfolio_pv(prior.fit.bundle, positions)
    current = portfolio_pv(latest.fit.bundle, positions)
    if not math.isclose(quote_risk.pv, previous, rel_tol=1e-12, abs_tol=1e-7):
        raise ValueError("Quote risk does not reconcile to prior PV")
    by_quote = {name: moves[name] * quote_risk.values[name] for name in moves}
    by_trade = {}
    for position in positions:
        name = position.instrument.name
        change = position_pv(latest.fit.bundle, position) - position_pv(prior.fit.bundle, position)
        by_trade[name] = by_trade.get(name, 0.0) + change
    predicted = math.fsum(by_quote.values())
    return Explain(previous, current, predicted, current - previous - predicted, by_quote, by_trade)
