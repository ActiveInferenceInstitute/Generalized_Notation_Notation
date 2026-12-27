"""Exact testing from delayed reports. Run from the checkout with its GNN reader."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import prod
from pathlib import Path

from gnn.parsers import parse_gnn_file_structured

MODEL = Path(__file__).with_name("delayed_retry.gnn.md")
SIZE = Q(1, 10)
LABELS = ("blank", "zero", "one")


def law(xs):
    if any(x < 0 for x in xs) or sum(xs) != 1:
        raise ValueError("Expected a nonnegative probability law")
    return xs


def read(path=MODEL):
    """Require unambiguous axes, wiring and literal decimal rows for this example."""
    parsed = parse_gnn_file_structured(path)
    if not parsed.success or not parsed.model:
        raise ValueError(f"Could not parse {path.name}: {parsed.errors}")
    model = parsed.model
    dims = {"D": [2], "s": [2], "A": [3, 2], "o": [3], "B": [2, 2], "u": [2]}
    if sorted((v.name, v.dimensions) for v in model.variables) != sorted(dims.items()):
        raise ValueError("Unexpected axes")
    edges = [
        (c.source_variables, c.target_variables, c.connection_type.name)
        for c in model.connections
    ]
    expected = [
        ([x], [z], "DIRECTED" if link == ">" else "UNDIRECTED")
        for x, link, z in ("D>s", "s-A", "A-o", "B>u", "u>s")
    ]
    if sorted(edges) != sorted(expected):
        raise ValueError("Unexpected queue wiring")
    # Parse source decimals a second time, without rounding through binary floats.
    raw = path.read_text(encoding="utf-8")
    header = "## InitialParameterization"
    if raw.count(header) != 1:
        raise ValueError("Expected one parameter section")
    arrays = {}
    for line in raw.split(header)[1].split("##")[0].strip().splitlines():
        name, _, rhs = line.partition("=")
        name = name.strip()
        rhs = rhs.strip()
        if (
            name in arrays
            or name not in ("D", "A", "B")
            or not (rhs.startswith("{(") and rhs.endswith(")}"))
        ):
            raise ValueError("Invalid or duplicate parameter")
        value = rhs[1:-1].replace("(", "[").replace(")", "]")
        arrays[name] = json.loads(
            value if name == "D" else "[" + value + "]", parse_float=Q, parse_int=Q
        )
    if sorted(p.name for p in model.parameters) != ["A", "B", "D"] or set(arrays) != {
        "A",
        "B",
        "D",
    }:
        raise ValueError("Require exactly D, A and B")
    for p in model.parameters:
        shape = [len(arrays[p.name])]
        if p.name != "D":
            shape.append(2)
            if any(len(row) != 2 for row in arrays[p.name]):
                raise ValueError("Expected two columns")
        if dims[p.name] != shape:
            raise ValueError("Parameter has the wrong shape")
        rows = [arrays[p.name]] if p.name == "D" else arrays[p.name]
        derived = [p.value] if p.name == "D" else p.value
        if (
            any(type(x) is not Q for row in rows for x in row)
            or [[Q(str(x)) for x in row] for row in derived] != rows
        ):
            raise ValueError("Parsed parameters differ from exact decimals")
    d, a, b = (arrays[key] for key in ("D", "A", "B"))
    law(d)
    for matrix in (a, b):
        for col in zip(*matrix, strict=True):
            law(col)
    return d, a, b


def observe(sensor, distribution):
    return law(
        tuple(
            sum(x * y for x, y in zip(row, distribution, strict=True)) for row in sensor
        )
    )


def scores(p, q):
    """Comparator mass grouped by likelihood ratio, including zero scores."""
    bins = defaultdict(Q)
    for x, y in zip(law(p), law(q), strict=True):
        if y:
            bins[x / y] += y
        elif x:
            raise ValueError("Candidate must be dominated by comparator")
    return dict(bins)


def independent(p, q, n):
    """Yield likelihood histograms for 0 through n independent experiments."""
    if n < 0:
        raise ValueError("Negative horizon")
    kernel = scores(p, q)
    hist = {Q(1): Q(1)}
    yield hist
    for _ in range(n):
        fresh = defaultdict(Q)
        for a, x in hist.items():
            for b, y in kernel.items():
                fresh[a * b] += x * y
        hist = dict(fresh)
        yield hist


def optimal(hist, size=SIZE):
    if (
        not 0 <= size <= 1
        or not hist
        or min(hist) < 0
        or min(hist.values()) <= 0
        or sum(hist.values()) != 1
        or sum(s * q for s, q in hist.items()) != 1
    ):
        raise ValueError("Invalid test budget or likelihood distribution")
    power = used = Q(0)
    for s, mass in sorted(hist.items(), reverse=True):
        take = min(size - used, mass)
        used += take
        power += s * take
        if used == size:
            return dict(
                false_positive=used, power=power, cutoff=s, tie_probability=take / mass
            )
    raise ArithmeticError("Unreachable budget")


def at(rule, score):
    return (
        rule["tie_probability"]
        if score == rule["cutoff"]
        else Q(score > rule["cutoff"])
    )


def refresh(p, q, n, rate, marked):
    """First draw is fresh. Later ticks refresh or duplicate the preceding report."""
    if not 1 <= n <= 8 or not 0 <= rate <= 1:
        raise ValueError("Use 1 to 8 observations and a probability")
    # With hidden flags, marginalize before forming ratios. The previous
    # report is observable even when the cause of a repeat is not.
    bins = defaultdict(Q)
    for word in product(range(len(p)), repeat=n):
        for flags in product((0, 1), repeat=n - 1) if marked else [None]:

            def mass(dist, word=word, flags=flags):
                w = dist[word[0]]
                for i, (old, y) in enumerate(zip(word, word[1:])):
                    fresh = rate * dist[y]
                    copy = (1 - rate) * (old == y)
                    w *= (
                        (fresh + copy)
                        if flags is None
                        else (fresh if flags[i] else copy)
                    )
                return w

            a, b = mass(p), mass(q)
            if b:
                bins[a / b] += b
            elif a:
                raise ValueError("Non-dominated word")
    return optimal(bins)


def held(sensor, policies, n):
    """Conditionally independent sensing of a single persistent command."""
    if not 1 <= n <= 8:
        raise ValueError("Use 1 to 8 readings")

    def words(policy):
        return [
            sum(w * prod(sensor[y][i] for y in word) for i, w in enumerate(policy))
            for word in product(range(len(sensor)), repeat=n)
        ]

    return optimal(scores(*(words(col) for col in policies)))


def report(path=MODEL):
    d, a, b = read(path)
    policies = tuple(zip(*b, strict=True))
    p, q = (observe(a, col) for col in policies)
    rules = {
        str(k): optimal(hist)
        for k, hist in enumerate(independent(p, q, 64))
        if k in (1, 4, 48, 63, 64)
    }
    replay = {
        label: sum(
            x * at(rules["64"], (i / j) ** 64)
            for x, i, j in zip(dist, p, q, strict=True)
            if j
        )
        for label, dist in (("power", p), ("false_positive", q))
    }
    return {
        "schema": "observable-evidence/v1",
        "reports": LABELS,
        "policies": ("candidate", "comparator"),
        "D": d,
        "A": a,
        "B": b,
        "first": observe(a, d),
        "fresh": [p, q],
        "blocks": rules,
        "replayed64": replay,
        "four": {
            "held": held(a, policies, 4),
            "hidden": refresh(p, q, 4, Q(1, 2), False),
            "marked": refresh(p, q, 4, Q(1, 2), True),
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), default=str, sort_keys=True, indent=2))
