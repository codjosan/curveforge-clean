"""Versioned JSON Lines quote stream and independent atomic market updates."""

from dataclasses import asdict
import json
import math

from curveforge.fixtures import Tick


def decode(line):
    record = json.loads(line)
    if not isinstance(record, dict) or record.keys() != {"sequence", "shifts_bp"}:
        raise ValueError("Tick needs sequence and shifts_bp")
    if not isinstance(record["shifts_bp"], list):
        raise ValueError("shifts_bp must be an ordered list")
    shifts = []
    for entry in record["shifts_bp"]:
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError("Every shift requires a quote ID and value")
        shifts.append(tuple(entry))
    tick = Tick(record["sequence"], tuple(shifts))
    validate_tick(tick)
    return tick


def validate_tick(tick):
    if type(tick.sequence) is not int or tick.sequence < 1:
        raise ValueError("Sequence must be a positive integer")
    if not tick.shifts_bp:
        raise ValueError("Tick has no quote updates")
    seen = set()
    for name, move in tick.shifts_bp:
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("Quote names in a tick must be unique and nonempty")
        if type(move) not in (int, float) or not math.isfinite(move):
            raise ValueError("Quote moves must be finite numbers")
        seen.add(name)


def encode(tick):
    validate_tick(tick)
    return json.dumps(asdict(tick), separators=(",", ":"), allow_nan=False)


def read_ticks(lines):
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            yield decode(line)
        except ValueError as error:
            raise ValueError(f"Line {number}: {error}") from error


def shifted_market(market, tick, previous_sequence):
    validate_tick(tick)
    if tick.sequence != previous_sequence + 1:
        raise ValueError(f"Expected sequence {previous_sequence + 1}, received {tick.sequence}")
    known = {quote.name for quote in market.quotes}
    if any(name not in known for name, _ in tick.shifts_bp):
        raise ValueError("Tick refers to unknown quote")
    updated = market
    for name, shift in tick.shifts_bp:
        updated = updated.bump(name, shift)
    return updated
