"""Implement these entry points without modifying the fixture or evaluator."""

from curveforge.contracts import Settings


def quote_jacobian(market, parameters):
    """Return raw decimal quote derivatives by ordered log-factor parameter."""
    raise NotImplementedError("Implement sparse or analytic quote derivatives")


def calibrate(market, settings=Settings(), initial=None):
    """Return a Fit. See SPEC.md for objective, bounds and failure semantics."""
    raise NotImplementedError("Implement deterministic calibration")


def quote_risk(market, fit, positions, settings=Settings()):
    """Return QuoteRisk, in currency per +1bp movement of one market quote."""
    raise NotImplementedError("Implement implicit or adjoint quote risk")


class Replay:
    def __init__(self, market, positions, settings=Settings()):
        raise NotImplementedError("Implement the baseline and warm-start state")

    def apply(self, tick):
        """Return a committed Snapshot or raise with no state change."""
        raise NotImplementedError

    def snapshot(self):
        raise NotImplementedError
