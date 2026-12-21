"""Read one private GNN extension, then compare two coordinates of a measurement."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Literal

from defusedxml import ElementTree

from gnn.parsers import GNNInternalRepresentation, MarkdownGNNParser
from gnn.parsers.binary_parser import safe_pickle_load
from gnn.parsers.common import ConnectionType, DataType
from gnn.parsers.model_semantics import compare_semantics

HEADING = "X-GNN-BoundaryTrialV1"
_FAHRENHEIT_SCALE = 9 / 5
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


def _unique_fields(pairs: Iterable[tuple[str | None, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if not name or name in result:
            raise ValueError(f"missing or repeated field {name!r}")
        result[name] = value
    return result


def reopen_export(
    model: GNNInternalRepresentation, artifact: Path
) -> GNNInternalRepresentation:
    """Require a Step 7 section transport that preserves this private example."""
    trial = read_trial(model)
    if trial is None:
        raise ValueError("missing private boundary trial")

    if artifact.suffix == ".dsl":
        source = artifact.read_text(encoding="utf-8")
    else:
        # Reconstruct the document from authored sections. Never infer a
        # reporting convention from graph attributes or a summary.
        if artifact.suffix in {".json", ".pickle"} and not artifact.name.endswith(
            ".geo-infer.json"
        ):
            if artifact.suffix == ".json":
                payload = json.loads(
                    artifact.read_bytes(), object_pairs_hook=_unique_fields
                )
            else:
                with artifact.open("rb") as stream:
                    payload = safe_pickle_load(stream)
            if (
                not isinstance(payload, dict)
                or payload.get("extensions") != model.extensions
            ):
                raise ValueError("changed or missing extensions")
            sections = payload.get("raw_sections")
        elif artifact.suffix == ".xml":
            root = ElementTree.fromstring(artifact.read_bytes(), forbid_dtd=True)
            if root.tag != "gnn_model" or len(root.findall("sections")) != 1:
                raise ValueError("expected one GNN section list")
            sections = _unique_fields(
                (
                    node.get("name"),
                    "\n".join(line.text or "" for line in node.findall("line")),
                )
                for node in root.findall("sections/section")
            )
        else:
            raise ValueError(
                "this trial requires a Step 7 JSON, XML, pickle or DSL export"
            )
        if not sections or sections != model.raw_sections:
            raise ValueError("changed or missing source sections")
        source = "\n\n".join(f"## {name}\n{value}" for name, value in sections.items())

    result = MarkdownGNNParser().parse_string(source)
    if not result.success or result.model is None:
        raise ValueError(result.errors)
    other = result.model
    if read_trial(other) != trial or other.extensions != model.extensions:
        raise ValueError("private trial or opaque extension changed")
    _, _, changed = compare_semantics(model, other)
    if changed:
        raise ValueError(f"model changed during export in {changed}")
    return other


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
    model: GNNInternalRepresentation, report: Literal["point", "centred", "threshold"]
) -> tuple[dict[str, float], str | None]:
    """Match a report to its form, convention and distinct parameter names."""
    reading_form = "point" if report == "point" else "interval"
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
    names = {"prior_mean", "prior_variance", "noise_variance"}
    bin_kind = trial.fields["reading"].get("convention.bin")
    if report == "threshold":
        if bin_kind not in {"below", "at-or-above"}:
            raise ValueError("expected a threshold bin of below or at-or-above")
        names.add("threshold")
    elif report == "centred":
        if bin_kind != "centred":
            raise ValueError("expected the centre of a bin")
        names.update(("observed", "half_width"))
    else:
        if bin_kind is not None:
            raise ValueError("point form cannot declare a bin")
        names.add("observed")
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
    return parameters, bin_kind


def _fahrenheit_moments(mean: float, variance: float) -> tuple[float, float]:
    converted = (
        _FAHRENHEIT_SCALE * (mean - 273.15) + 32,
        _FAHRENHEIT_SCALE**2 * variance,
    )
    if not all(math.isfinite(x) for x in converted):
        raise ValueError("posterior moments overflow the Fahrenheit coordinate")
    return converted


def experiment(model: GNNInternalRepresentation) -> tuple[Update, Update]:
    """Condition on a point and compare two descriptions of the same density."""
    parameters, _ = _parameters(model, "point")
    mu, y = parameters["prior_mean"], parameters["observed"]
    p, r = parameters["prior_variance"], parameters["noise_variance"]
    # Subtract in the source units. Converting two close absolute readings
    # separately can erase their residual before conditioning.
    kelvin = _condition(mu, p, r, y, 0.5)
    mean, variance = _fahrenheit_moments(kelvin.mean, kelvin.variance)
    fahrenheit = Update(
        mean, variance, kelvin.kl, kelvin.vfe + math.log(_FAHRENHEIT_SCALE), kelvin.mass
    )
    return kelvin, fahrenheit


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
    return _event_posterior(mu, p, r, first, variance, mass, -math.log(mass))


def _event_posterior(
    mu: float,
    p: float,
    r: float,
    first: float,
    variance: float,
    mass: float,
    vfe: float,
) -> BinUpdate:
    """Lift conditional moments of the standardized reading to the hidden state."""
    total = p + r
    gain = p / total
    point_variance = p * (r / total) if p <= r else r * gain
    posterior_variance = point_variance + gain * p * variance
    if not 0 < posterior_variance < math.inf:
        raise ValueError("unresolved posterior variance")
    return BinUpdate(
        mu + (p / math.sqrt(total)) * first,
        posterior_variance,
        vfe,
        mass,
    )


def _event_coordinates(kelvin: BinUpdate) -> tuple[BinUpdate, BinUpdate]:
    """An event has the same probability in either temperature coordinate."""
    mean, variance = _fahrenheit_moments(kelvin.mean, kelvin.variance)
    return kelvin, BinUpdate(mean, variance, kelvin.vfe, kelvin.mass)


def interval_experiment(
    model: GNNInternalRepresentation,
) -> tuple[BinUpdate, BinUpdate]:
    """Condition on one physical interval in kelvins and degrees Fahrenheit."""
    parameters, _ = _parameters(model, "centred")
    mu, y = parameters["prior_mean"], parameters["observed"]
    p, r = parameters["prior_variance"], parameters["noise_variance"]
    width = parameters["half_width"]
    if width <= 0:
        raise ValueError("bin half-width must be positive")
    return _event_coordinates(_condition_bin(mu, p, r, y, width))


def threshold_experiment(
    model: GNNInternalRepresentation,
) -> tuple[BinUpdate, BinUpdate]:
    """Condition on a bit reporting Y below or at least the stated threshold."""
    parameters, side = _parameters(model, "threshold")
    mu = parameters["prior_mean"]
    p, r = parameters["prior_variance"], parameters["noise_variance"]
    total = p + r
    if not math.isfinite(total):
        raise ValueError("expected a finite predictive variance")

    # Reflect a lower report so both events are upper tails. The standardized
    # threshold is invariant under a positive affine change of coordinates.
    direction = 1.0 if side == "at-or-above" else -1.0
    cut = direction * (parameters["threshold"] - mu) / math.sqrt(total)
    if not -6 <= cut <= 6:
        raise ValueError("threshold outside the supported standardized range")
    small = 0.5 * math.erfc(abs(cut) / math.sqrt(2))
    mass = small if cut >= 0 else 1 - small
    vfe = -math.log(small) if cut >= 0 else -math.log1p(-small)
    ratio = NormalDist().pdf(cut) / mass
    variance = 1 + ratio * (cut - ratio)
    if not 0 < variance <= 1:
        raise ValueError("unresolved threshold moments")
    kelvin = _event_posterior(mu, p, r, direction * ratio, variance, mass, vfe)
    return _event_coordinates(kelvin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exports", type=Path, help="Check a local Step 7 export directory"
    )
    args = parser.parse_args()
    for name, calculate in (
        ("temperature", experiment),
        ("interval", interval_experiment),
        ("threshold", threshold_experiment),
    ):
        path = Path(__file__).with_name(f"{name}.md")
        result = MarkdownGNNParser().parse_string(path.read_text(encoding="utf-8"))
        if not result.success or result.model is None:
            raise ValueError(result.errors)
        trial = read_trial(result.model)
        if trial is not None:
            print(name, "uninterpreted fields", trial.unknown)
        kelvin, fahrenheit = calculate(result.model)
        if args.exports is not None:
            for kind in ("json", "xml", "pickle", "dsl"):
                artifact = args.exports / name / f"{name}_{kind}.{kind}"
                reopened = reopen_export(result.model, artifact)
                if calculate(reopened) != (kelvin, fahrenheit):
                    raise ValueError(f"changed inference in {artifact.name}")
                print(name, kind, "verified")
        print(name, "K", kelvin)
        print(name, "°F", fahrenheit)
        print("VFE difference in nats", fahrenheit.vfe - kelvin.vfe)
