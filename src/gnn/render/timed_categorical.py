"""Lower ordered, slice-qualified categorical tables to a finite joint chain.

A table stores the child first and the first axis fastest. Each latent child
is at offset 1. All other axes have offset 0. At a given slice, the optional
choice precedes the outcome. Both may affect the next latent state. The
action controls the transition, including the one after the last observation.

State tuples follow state_order with the rightmost factor varying fastest.
Joint observations have the outcome varying fastest. All probability entries
and products are exact until the final conversion to binary64.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import Any

__all__ = ["TimedModelError", "lower_timed_model"]

_MAX_CELLS = 1_000_000
_FIELDS = {
    "profile",
    "storage",
    "state_order",
    "action",
    "choice",
    "outcome",
    "domains",
    "prior",
    "tables",
    "trace",
    "utility",
}
_PROBABILITY = re.compile(r"[+-]?(?:[0-9]+(?:/[0-9]+)?|[0-9]*\.[0-9]+)")


class TimedModelError(ValueError):
    """The declared model cannot be lowered without changing its semantics."""


def _object(value: object, keys: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or len(value) != len(keys) or value.keys() != keys:
        raise TimedModelError(f"{label} requires exactly {sorted(keys)}")
    return value


def _name(value: object) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise TimedModelError("names must be nonempty strings without outer whitespace")
    return value


def _probability(value: object, label: str) -> Fraction:
    if type(value) is int and value in (0, 1):
        return Fraction(value)
    if type(value) is str and len(value) <= 64 and _PROBABILITY.fullmatch(value):
        try:
            p = Fraction(value)
        except ZeroDivisionError as exc:
            raise TimedModelError(f"{label} has a zero denominator") from exc
        if 0 <= p <= 1:
            return p
    raise TimedModelError(
        f"{label} requires exact probabilities in [0, 1] as rational or decimal strings or integers"
    )


def _cells(values: object, size: int, width: int, label: str) -> list[Fraction]:
    if type(values) is not list or len(values) != size:
        raise TimedModelError(f"{label} requires {size} cells")
    data = [_probability(v, label) for v in values]
    for i in range(0, size, width):
        if sum(data[i : i + width]) != 1:
            raise TimedModelError(f"{label} column {i // width} must sum to one")
    return data


@dataclass(frozen=True)
class _Kernel:
    width: int
    strides: dict[str, int]
    values: list[Fraction]

    def column(self, binding: dict[str, int]) -> list[Fraction]:
        """Select the contiguous child law at an assignment to the named parents."""
        start = sum(stride * binding[name] for name, stride in self.strides.items())
        return self.values[start : start + self.width]


def _kernels(
    tables: object,
    domains: dict[str, int],
    roles: dict[str, str],
    outcome: str,
    choice: str | None,
) -> dict[str, _Kernel]:
    if type(tables) is not dict or len(tables) != len(domains) - 1:
        raise TimedModelError("require one table per latent or observed child")
    kernels: dict[str, _Kernel] = {}
    total = 0
    for label, raw in tables.items():
        table = _object(raw, {"axes", "cells"}, _name(label))
        axes = table["axes"]
        if type(axes) is not list or not 1 <= len(axes) <= len(domains) + 1:
            raise TimedModelError(f"{label} requires an ordered child and parent axes")
        child = ""
        strides: dict[str, int] = {}
        size = 1
        for i, raw_axis in enumerate(axes):
            axis = _object(
                raw_axis, {"name", "role", "size", "offset"}, f"{label} axis {i}"
            )
            name = _name(axis["name"])
            role = roles.get(name)
            if role is None or axis["role"] != role:
                raise TimedModelError(f"{label} unknown name or wrong role for {name}")
            if type(axis["size"]) is not int or axis["size"] != domains[name]:
                raise TimedModelError(f"{label} incorrect size for {name}")
            offset = int(i == 0 and role == "latent")
            if type(axis["offset"]) is not int or axis["offset"] != offset:
                raise TimedModelError(f"{label} requires offset {offset} for {name}")
            if i == 0:
                if role == "action" or name in kernels:
                    raise TimedModelError(f"{label} invalid or duplicate child {name}")
                child = name
            else:
                if name in strides:
                    raise TimedModelError(f"{label} duplicate parent {name}")
                # This topological order also excludes self-loops and Q <-> R cycles.
                if roles[child] == "observed" and not (
                    role == "latent" or (child == outcome and name == choice)
                ):
                    raise TimedModelError(
                        f"{label} invalid same-slice parent {name} of {child}"
                    )
                strides[name] = size
            size *= domains[name]
        total += size
        if total > _MAX_CELLS:
            raise TimedModelError("input tables exceed the cell limit")
        width = domains[child]
        kernels[child] = _Kernel(
            width, strides, _cells(table["cells"], size, width, label)
        )
    return kernels


def _trace(
    model: dict[str, Any],
    domains: dict[str, int],
    roles: dict[str, str],
    action: str,
    outcome: str,
    choice: str | None,
) -> dict[str, list[int]]:
    trace = _object(
        model["trace"], {k for k, role in roles.items() if role != "latent"}, "trace"
    )
    if type(trace[outcome]) is not list or not 2 <= len(trace[outcome]) <= 64:
        raise TimedModelError("trace requires 2 to 64 observations")
    t = len(trace[outcome])
    for name, labels in trace.items():
        if type(labels) is not list or len(labels) != t - int(name == action):
            raise TimedModelError(f"wrong trace length for {name}")
        if any(type(v) is not int or not 0 <= v < domains[name] for v in labels):
            raise TimedModelError(f"out-of-domain trace value for {name}")
    n = math.prod(domains[k] for k in model["state_order"])
    a, r, q = domains[action], domains[outcome], domains[choice] if choice else 1
    cells = n + (t - 1 + a) * n * n + t * q * r * (n + 1) + q * r * n + q * n + r
    if cells > _MAX_CELLS or a * q * r * n > _MAX_CELLS:
        raise TimedModelError("joint expansion exceeds the cell limit")
    return trace


def _float(p: Fraction) -> float:
    scaled = float(p)
    if p and scaled == 0:
        raise TimedModelError("positive probability underflows binary64")
    return scaled


def _utility(raw: object, size: int) -> list[float]:
    if type(raw) is not list or len(raw) != size:
        raise TimedModelError("utility requires one value per outcome")
    try:
        if all(type(v) in (int, float) and math.isfinite(v) for v in raw):
            return [float(v) for v in raw]
    except OverflowError as exc:
        raise TimedModelError("utility overflows binary64") from exc
    raise TimedModelError("utility requires finite numbers")


def _support(
    prior: list[float],
    steps: list[list[list[float]]],
    sensor: list[list[float]],
    symbols: list[int],
    future: list[list[list[float]]],
    choice: list[list[float]],
) -> None:
    """Reject conditioning on an impossible history or prospective choice."""

    def advance(matrix: list[list[float]], current: set[int]) -> set[int]:
        return {j for j, row in enumerate(matrix) if any(row[i] for i in current)}

    reachable = {i for i, p in enumerate(prior) if p}
    for t, symbol in enumerate(symbols):
        reachable = {i for i in reachable if sensor[symbol][i]}
        if not reachable:
            raise TimedModelError(f"zero evidence probability at slice {t}")
        if t < len(steps):
            reachable = advance(steps[t], reachable)
    for u, transition in enumerate(future):
        predicted = advance(transition, reachable)
        for q, row in enumerate(choice):
            if not any(row[i] for i in predicted):
                raise TimedModelError(
                    f"zero prospective mass for choice {q} under action {u}"
                )


def lower_timed_model(model: object) -> dict[str, Any]:
    """Validate a timed categorical object and materialize its column-stochastic chain.

    Accept 1–16 latent factors, one action, one outcome and an optional choice
    with at least two values. Each width is at most 256. Traces have 2–64
    slices. Input tables, the dense result and candidate evaluation each have
    a one-million-cell budget. Probability strings have at most 64 characters.
    Bare integer probabilities are also accepted. Floating inputs are allowed
    only for utilities.
    """
    data = _object(model, _FIELDS, "timed model")
    _name(data["profile"])
    if data["storage"] != "first-axis-fastest":
        raise TimedModelError("storage must be first-axis-fastest")
    order = data["state_order"]
    if type(order) is not list or not 1 <= len(order) <= 16:
        raise TimedModelError("state_order requires 1 to 16 factors")
    action, outcome = _name(data["action"]), _name(data["outcome"])
    choice = _name(data["choice"]) if data["choice"] is not None else None
    roles = {_name(k): "latent" for k in order}
    roles.update({action: "action", outcome: "observed"})
    if choice:
        roles[choice] = "observed"
    if len(roles) != len(order) + 2 + int(choice is not None):
        raise TimedModelError(
            "state, action, choice and outcome names must be distinct"
        )
    d = _object(data["domains"], set(roles), "domains")
    if any(type(size) is not int or not 1 <= size <= 256 for size in d.values()):
        raise TimedModelError("domain sizes must be integers in [1, 256]")
    if choice and d[choice] < 2:
        raise TimedModelError("an explicit choice needs at least two values")
    trace = _trace(data, d, roles, action, outcome, choice)
    utility = _utility(data["utility"], d[outcome])
    tables = _kernels(data["tables"], d, roles, outcome, choice)
    priors = _object(data["prior"], set(order), "prior")
    initial = [_cells(priors[k], d[k], d[k], k) for k in order]
    prior = [_float(math.prod(row, start=Fraction(1))) for row in product(*initial)]
    states = [
        dict(zip(order, indices, strict=True))
        for indices in product(*(range(d[k]) for k in order))
    ]

    def transition(t: int, u: int) -> list[list[float]]:
        """Freeze only known parents. Enumerate next states in the declared order."""
        evidence = {outcome: trace[outcome][t], action: u}
        if choice:
            evidence[choice] = trace[choice][t]
        rows: list[list[float]] = [[] for _ in states]
        for state in states:
            parents = state | evidence
            columns = [tables[k].column(parents) for k in order]
            for row, mass in zip(rows, product(*columns), strict=True):
                row.append(_float(math.prod(mass, start=Fraction(1))))
        return rows

    t_count = len(trace[outcome])
    steps = [transition(t, u) for t, u in enumerate(trace[action])]
    future = [transition(t_count - 1, u) for u in range(d[action])]
    # The choice law is retained for evidence. For an intervention the
    # consumer selects the corresponding outcome law without weighting by Q.
    q_count = d[choice] if choice else 1
    q_cols = [
        tables[choice].column(state) if choice else [Fraction(1)] for state in states
    ]
    laws = []
    sensor = []
    for q in range(q_count):
        cols = [
            tables[outcome].column(state | {choice: q} if choice else state)
            for state in states
        ]
        laws.append([[_float(p) for p in row] for row in zip(*cols, strict=True)])
        for row in zip(*cols, strict=True):
            sensor.append(
                [_float(p * q_col[q]) for p, q_col in zip(row, q_cols, strict=True)]
            )
    q_rows = [[_float(p) for p in row] for row in zip(*q_cols, strict=True)]
    symbols = [
        (trace[choice][t] if choice else 0) * d[outcome] + r
        for t, r in enumerate(trace[outcome])
    ]
    _support(prior, steps, sensor, symbols, future, q_rows)
    return {
        "prior": prior,
        "steps": steps,
        "future": future,
        "sensors": [[row.copy() for row in sensor] for _ in symbols],
        "observed": [
            [float(i == symbol) for i in range(len(sensor))] for symbol in symbols
        ],
        "laws": laws,
        "choice": q_rows,
        "utility": utility,
    }
