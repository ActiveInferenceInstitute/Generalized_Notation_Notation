"""Read one private GNN extension, then compare two coordinates of a measurement."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

from gnn.parsers import GNNInternalRepresentation, MarkdownGNNParser
from gnn.parsers.common import ConnectionType, DataType

HEADING = "X-GNN-BoundaryTrialV1"
_FIELD = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]*(?:\.[a-zA-Z][a-zA-Z0-9_-]*)*")
_KNOWN = {"unit", "form", "support", "convention"}
_FORMS = {"point", "interval", "range", "distribution", "samples", "?"}


@dataclass(frozen=True)
class Trial:
    """Preserve the fields and name each uninterpreted (variable, key) pair."""

    fields: dict[str, dict[str, str]]
    unknown: tuple[tuple[str, str], ...]


def read_trial(model: GNNInternalRepresentation) -> Trial | None:
    """Opt in by exact heading and match each parsed variable name exactly once."""
    if HEADING not in model.extensions:
        return None
    body = model.extensions[HEADING]
    if not isinstance(body, str):
        raise ValueError("expected a text extension")
    declared = Counter(v.name for v in model.variables)
    entries: dict[str, dict[str, str]] = {}
    unknown: list[tuple[str, str]] = []
    for line in body.splitlines():
        if not line.strip():
            continue
        label, colon, pairs = line.partition(":")
        name = label.strip()
        if not colon or not name:
            raise ValueError(f"invalid declaration {line!r}")
        if not declared[name]:
            raise ValueError(f"unknown variable {name!r}")
        if declared[name] != 1 or name in entries:
            raise ValueError(f"duplicate variable {name!r}")
        fields: dict[str, str] = {}
        for pair in pairs.split(";"):
            key, equals, value = pair.partition("=")
            key, value = key.strip(), value.strip()
            if not _FIELD.fullmatch(key) or not equals or not value:
                raise ValueError(f"invalid field {pair!r} on {name}")
            if key in fields:
                raise ValueError(f"duplicate field {name}.{key}")
            if key == "form" and value not in _FORMS:
                raise ValueError(f"unsupported form {value!r} on {name}")
            if key not in _KNOWN and not key.startswith("convention."):
                unknown.append((name, key))
            fields[key] = value
        entries[name] = fields
    if not entries:
        raise ValueError("empty private boundary trial")
    return Trial(entries, tuple(unknown))


@dataclass(frozen=True)
class Update:
    """Posterior moments, information gain, variational free energy and bin mass."""

    mean: float
    variance: float
    kl: float
    vfe: float
    mass: float


def _condition(mu: float, p: float, r: float, y: float, half_width: float) -> Update:
    """Solve the scalar Gaussian update and evaluate the objective at the posterior."""
    m = mu + p / (p + r) * (y - mu)
    v = p * r / (p + r)
    kl = 0.5 * (math.log(p / v) + (v + (m - mu) ** 2) / p - 1)
    cost = 0.5 * (math.log(2 * math.pi * r) + (v + (y - m) ** 2) / r)
    predictive = NormalDist(mu, math.sqrt(p + r))
    mass = predictive.cdf(y + half_width) - predictive.cdf(y - half_width)
    return Update(m, v, kl, kl + cost, mass)


def experiment(model: GNNInternalRepresentation) -> tuple[Update, Update]:
    """Evaluate this example's measurement in kelvins and degrees Fahrenheit."""
    trial = read_trial(model)
    if trial is None:
        raise ValueError("missing private boundary trial")
    for name, form in (("temperature", "distribution"), ("reading", "point")):
        fields = trial.fields.get(name, {})
        if fields.get("unit") != "K" or fields.get("form") != form:
            raise ValueError(f"expected unit K and form {form} for {name}")
        if fields.get("support") != "cell centre":
            raise ValueError(f"unexpected support for {name}")
    if (
        trial.fields["temperature"].get("convention") != "thermodynamic temperature"
        or trial.fields["reading"].get("convention.reference") != "absolute zero"
    ):
        raise ValueError("unexpected thermometer convention")
    if (
        len(model.connections) != 1
        or model.connections[0].connection_type != ConnectionType.DIRECTED
        or model.connections[0].source_variables != ["temperature"]
        or model.connections[0].target_variables != ["reading"]
    ):
        raise ValueError("expected one directed thermometer connection")
    parameters = {parameter.name: parameter.value for parameter in model.parameters}
    if len(parameters) != len(model.parameters) or set(parameters) != {
        "prior_mean",
        "prior_variance",
        "noise_variance",
        "observed",
    }:
        raise ValueError("expected four distinct thermometer parameters")
    if any(
        type(x) not in (int, float) or not math.isfinite(x) for x in parameters.values()
    ):
        raise ValueError("expected finite scalar parameters")
    required = {"temperature", "reading", *parameters}
    if (
        {v.name for v in model.variables} != required
        or len(model.variables) != len(required)
        or any(
            v.dimensions != [1] or v.data_type != DataType.FLOAT
            for v in model.variables
        )
    ):
        raise ValueError("expected six scalar float declarations")
    mu, y = parameters["prior_mean"], parameters["observed"]
    p, r = parameters["prior_variance"], parameters["noise_variance"]
    if min(p, r) <= 0:
        raise ValueError("both variances must be positive")
    scale = 9 / 5
    return (
        _condition(mu, p, r, y, 0.5),
        _condition(
            scale * (mu - 273.15) + 32,
            scale**2 * p,
            scale**2 * r,
            scale * (y - 273.15) + 32,
            scale * 0.5,
        ),
    )


if __name__ == "__main__":
    result = MarkdownGNNParser().parse_string(
        Path(__file__).with_name("temperature.md").read_text(encoding="utf-8")
    )
    if not result.success or result.model is None:
        raise ValueError(result.errors)
    trial = read_trial(result.model)
    if trial is not None:
        print("Uninterpreted fields", trial.unknown)
    kelvin, fahrenheit = experiment(result.model)
    print("K", kelvin)
    print("°F", fahrenheit)
    print("VFE difference in nats", fahrenheit.vfe - kelvin.vfe)
