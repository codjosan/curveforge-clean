"""Data contracts for curve calibration, quote risk, and replay snapshots."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Settings:
    loss: str = "linear"
    huber_cutoff: float = 2.0
    smoothness: float = 0.0
    min_forward: float = -0.12
    max_forward: float = 0.20
    max_iterations: int = 80

    def __post_init__(self):
        numbers = (self.huber_cutoff, self.smoothness, self.min_forward, self.max_forward)
        if any(not math.isfinite(value) for value in numbers):
            raise ValueError("Settings must be finite")
        if self.loss not in ("linear", "huber") or self.huber_cutoff <= 0 or self.smoothness < 0:
            raise ValueError("Invalid loss settings")
        if self.min_forward >= self.max_forward:
            raise ValueError("Invalid forward interval")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("Invalid iteration limit")


@dataclass(frozen=True)
class Fit:
    bundle: object
    converged: bool
    iterations: int
    objective: float
    quote_evaluations: int
    active_bounds: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class QuoteRisk:
    values: dict[str, float]
    pv: float
    method: str


@dataclass(frozen=True)
class Snapshot:
    sequence: int
    market: object
    fit: Fit
    pv: float
