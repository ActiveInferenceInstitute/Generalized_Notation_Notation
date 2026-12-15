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


def _normal_mass(a: float, b: float) -> float:
    """Reflect right-tail bins before differencing the two tail probabilities."""
    left, right = (-b, -a) if a > 0 else (a, b)
    return 0.5 * (math.erfc(-right / math.sqrt(2)) - math.erfc(-left / math.sqrt(2)))


def _condition(mu: float, p: float, r: float, y: float, half_width: float) -> Update:
    """Solve the scalar Gaussian update and evaluate the objective at the posterior."""
    total = p + r
    if not math.isfinite(total):
        raise ValueError("expected a finite predictive variance")
    sigma = math.sqrt(total)
    gain, z = p / total, (y - mu) / sigma
    m = mu + gain * (y - mu)
    v = p * (r / total) if p <= r else r * gain

    # The variance term in twice the KL is -log(1 - gain) - gain.
    # Sum the positive series near zero. Near one the gain can round to 1.
    if gain <= 0.125:
        contraction = math.fsum(gain**n / n for n in range(2, 21))
    else:
        ratio = p / r
        log_ratio = (
            math.log1p(ratio) if math.isfinite(ratio) else math.log(p) - math.log(r)
        )
        contraction = log_ratio - gain
    kl = 0.5 * (contraction + gain * z * z)
    # At the exact posterior the VFE equals negative log predictive density.
    vfe = math.log(sigma) + 0.5 * (math.log(2 * math.pi) + z * z)

    # This interval is a separate diagnostic. Extremely wide forecasts can
    # put the two standardized endpoints within a few ulps of each other.
    h = half_width / sigma
    if h <= 0.125 and abs(z * h) + h * h / 2 <= 0.8:
        mass = _narrow_moments(z, h)[0]
    else:
        mass = _normal_mass(z - h, z + h)
    return Update(m, v, kl, vfe, mass)


def _parameters(
    model: GNNInternalRepresentation, reading_form: str
) -> dict[str, float]:
    """Require the declared form, dimensions and matching numerical inputs."""
    trial = read_trial(model)
    if trial is None:
        raise ValueError("missing private boundary trial")
    for name, form in (("temperature", "distribution"), ("reading", reading_form)):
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
    names = {"prior_mean", "prior_variance", "noise_variance", "observed"}
    if reading_form == "interval":
        if trial.fields["reading"].get("convention.bin") != "centred":
            raise ValueError("expected the centre of a bin")
        names.add("half_width")
    parameters = {parameter.name: parameter.value for parameter in model.parameters}
    if len(parameters) != len(model.parameters) or set(parameters) != names:
        raise ValueError(f"expected {len(names)} distinct thermometer parameters")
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
        raise ValueError("expected scalar float declarations")
    if min(parameters["prior_variance"], parameters["noise_variance"]) <= 0:
        raise ValueError("both variances must be positive")
    return parameters


def experiment(model: GNNInternalRepresentation) -> tuple[Update, Update]:
    """Condition on a point and compare two descriptions of the same density."""
    parameters = _parameters(model, "point")
    mu, y = parameters["prior_mean"], parameters["observed"]
    p, r = parameters["prior_variance"], parameters["noise_variance"]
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


@dataclass(frozen=True)
class BinUpdate:
    """Moments of a generally non-Gaussian posterior and evidence of the bin."""

    mean: float
    variance: float
    vfe: float
    mass: float


def _narrow_moments(centre: float, h: float) -> tuple[float, float, float]:
    """Mass, mean and variance of a standard normal restricted to centre ± h."""
    # Write z = centre + h*t. After removing the density at the centre,
    # exp(-centre*h*t - h²*t²/2) has coefficients given by its derivative.
    linear = -centre * h
    coefficients = [1.0, linear]
    for n in range(2, 41):
        coefficients.append((linear * coefficients[-1] - h**2 * coefficients[-2]) / n)

    def moment(power: int) -> float:
        # Half the integral over [-1, 1]. Odd powers integrate to zero.
        return math.fsum(
            coefficients[n] / (n + power + 1)
            for n in range(power % 2, len(coefficients), 2)
        )

    average = moment(0)
    offset = moment(1) / average
    return (
        2 * h * NormalDist().pdf(centre) * average,
        centre + h * offset,
        h**2 * (moment(2) / average - offset**2),
    )


def _condition_bin(mu: float, p: float, r: float, y: float, width: float) -> BinUpdate:
    """Average the conditional Gaussian over the reported part of the forecast."""
    total = p + r
    sigma = math.sqrt(total)
    centre, h = (y - mu) / sigma, width / sigma
    a, b = centre - h, centre + h
    if not (-6 <= a < b <= 6 and b - a >= 1e-3):
        raise ValueError("interval outside the supported standardized range")
    if h <= 0.125:
        mass, first, variance = _narrow_moments(centre, h)
    else:
        mass = _normal_mass(a, b)
        standard = NormalDist()
        first = (standard.pdf(a) - standard.pdf(b)) / mass
        second = 1 + (a * standard.pdf(a) - b * standard.pdf(b)) / mass
        variance = second - first**2
    if not (a <= first <= b and 0 < variance <= 1):
        raise ValueError("unresolved conditional moments")
    gain = p / total
    return BinUpdate(
        mu + gain * sigma * first,
        gain * r + gain * p * variance,
        -math.log(mass),
        mass,
    )


def interval_experiment(
    model: GNNInternalRepresentation,
) -> tuple[BinUpdate, BinUpdate]:
    """Condition on one physical interval in kelvins and degrees Fahrenheit."""
    parameters = _parameters(model, "interval")
    mu, y = parameters["prior_mean"], parameters["observed"]
    p, r = parameters["prior_variance"], parameters["noise_variance"]
    width = parameters["half_width"]
    if width <= 0:
        raise ValueError("bin half-width must be positive")
    scale = 9 / 5
    return (
        _condition_bin(mu, p, r, y, width),
        _condition_bin(
            scale * (mu - 273.15) + 32,
            scale**2 * p,
            scale**2 * r,
            scale * (y - 273.15) + 32,
            scale * width,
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
    interval = MarkdownGNNParser().parse_string(
        Path(__file__).with_name("interval.md").read_text(encoding="utf-8")
    )
    if not interval.success or interval.model is None:
        raise ValueError(interval.errors)
    kelvin_bin, fahrenheit_bin = interval_experiment(interval.model)
    print("K interval", kelvin_bin)
    print("°F interval", fahrenheit_bin)
