"""Check an opt-in consumer and the reference measure in one Gaussian update."""

import math
import runpy
from pathlib import Path

import pytest

from gnn.parsers import GNNFormat, GNNParsingSystem, MarkdownGNNParser
from gnn.parsers.model_semantics import compare_semantics, semantic_digest
from gnn.parsers.system import PARSER_REGISTRY, SERIALIZER_REGISTRY

ROOT = Path(__file__).resolve().parents[2] / "examples/boundary"
SOURCE = (ROOT / "temperature.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def example():
    return runpy.run_path(str(ROOT / "check.py"))


def model_from(source):
    parsed = MarkdownGNNParser().parse_string(source)
    assert parsed.success and parsed.model is not None, parsed.errors
    return parsed.model


def test_only_the_private_version_opts_in(example):
    source = SOURCE.split("## X-GNN-BoundaryTrialV1")[0]
    model = model_from(source)
    assert example["read_trial"](model) is None
    assert "α" in model.extensions["BoundaryAnnotation"]
    assert "wrapper" in model.extensions["X-NEST-BoundaryAnnotation"]
    assert (
        example["read_trial"](model_from(SOURCE.replace("TrialV1", "TrialV2"))) is None
    )
    with pytest.raises(ValueError, match="missing"):
        example["experiment"](model)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("", "empty"),
        ("unknown: unit=K", "unknown"),
        ("temperature: unit=K\ntemperature: unit=K", "duplicate"),
        ("temperature: unit=K; unit=degC", "duplicate"),
        ("temperature: form=imprecise", "form"),
        ("temperature: convention..reference=Kelvin", "field"),
        ("temperature: unit=", "field"),
        ("temperature: unit", "field"),
        ("temperature unit=K", "declaration"),
        ({"unit": "K"}, "text"),
    ],
)
def test_parser_preserves_but_trial_consumer_rejects(example, body, reason):
    model = model_from(SOURCE)
    model.extensions[example["HEADING"]] = body
    before = semantic_digest(model)
    with pytest.raises(ValueError, match=reason):
        example["read_trial"](model)
    assert semantic_digest(model) == before


def test_unknown_unit_and_unrecognized_fields_are_retained(example):
    model = model_from(SOURCE.replace("unit=K", "unit=?"))
    trial = example["read_trial"](model)
    assert trial.fields["reading"]["unit"] == "?"
    assert trial.fields["reading"]["instrument"] == "R1"
    assert trial.fields["reading"]["convention.reference"] == "absolute zero"
    assert trial.unknown == (("reading", "instrument"),)
    with pytest.raises(ValueError, match="unit"):
        example["experiment"](model)


@pytest.mark.parametrize("fmt", SERIALIZER_REGISTRY, ids=lambda fmt: fmt.value)
def test_private_trial_reopens_through_both_routes(example, fmt):
    system = GNNParsingSystem()
    digests = {}
    for unit in ("K", "degC"):
        source = SOURCE.replace("reading: unit=K", "reading: unit=" + unit)
        model = model_from(source)
        original = semantic_digest(model)
        if unit == "degC":
            assert original != semantic_digest(model_from(SOURCE))
        direct = PARSER_REGISTRY[fmt]().parse_string(
            SERIALIZER_REGISTRY[fmt]().serialize(model)
        )
        registered = system.parse_string(system.serialize(model, fmt), fmt)
        for route, result in (("registered", registered), ("direct", direct)):
            assert result.success and result.model is not None, result.errors
            trial = example["read_trial"](result.model)
            assert trial == example["read_trial"](model)
            assert trial.fields["reading"]["unit"] == unit
            assert result.model.extensions == model.extensions
            assert set(compare_semantics(model, result.model)[2]) <= {"raw_sections"}
            if unit == "K":
                assert example["experiment"](result.model) == example["experiment"](
                    model
                )
            else:
                with pytest.raises(ValueError, match="unit"):
                    example["experiment"](result.model)
            returned = model_from(system.serialize(result.model, GNNFormat.MARKDOWN))
            assert set(compare_semantics(model, returned)[2]) <= {"raw_sections"}
            assert returned.raw_sections.keys() == model.raw_sections.keys()
            for name, body in model.raw_sections.items():
                restored = returned.raw_sections[name]
                if name in {"StateSpaceBlock", "InitialParameterization"}:
                    assert sorted(restored.splitlines()) == sorted(body.splitlines())
                else:
                    assert restored == body
            digests[unit, route] = (
                semantic_digest(result.model),
                semantic_digest(returned),
            )
        assert semantic_digest(model) == original
    for route in ("registered", "direct"):
        for original_digest, changed in zip(
            digests["K", route], digests["degC", route], strict=True
        ):
            assert original_digest != changed


def test_vfe_and_posterior_against_numerical_integration(example):
    model = model_from(SOURCE)
    kelvin, fahrenheit = example["experiment"](model)
    # Composite midpoint quadrature over +/-10 prior standard deviations.
    dx = 0.002
    points = [270 + dx * (i + 0.5) for i in range(20000)]
    joint = [
        math.exp(-((x - 290) ** 2 / 8 + (292 - x) ** 2 / 2)) / (4 * math.pi)
        for x in points
    ]
    z = math.fsum(joint) * dx
    mean = math.fsum(x * w for x, w in zip(points, joint, strict=True)) * dx / z
    var = (
        math.fsum((x - mean) ** 2 * w for x, w in zip(points, joint, strict=True))
        * dx
        / z
    )
    assert kelvin.mean == pytest.approx(mean, abs=1e-11)
    assert kelvin.variance == pytest.approx(var, abs=1e-12)
    assert kelvin.vfe == pytest.approx(-math.log(z), abs=1e-12)
    assert fahrenheit.mean == pytest.approx(1.8 * (mean - 273.15) + 32, abs=1e-11)
    assert fahrenheit.variance == pytest.approx(1.8**2 * var, abs=1e-12)
    assert fahrenheit.vfe - kelvin.vfe == pytest.approx(math.log(1.8), abs=1e-12)
    assert fahrenheit.kl == pytest.approx(kelvin.kl, abs=1e-12)
    assert fahrenheit.mass == pytest.approx(kelvin.mass, abs=1e-12)
    assert kelvin.mass == pytest.approx(
        (math.erf(2.5 / math.sqrt(10)) - math.erf(1.5 / math.sqrt(10))) / 2
    )


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        ("temperature[1", "temperature[2", "scalar"),
        ("temperature>reading", "reading>temperature", "connection"),
        ("noise_variance = 1.0", "noise_variance = 0.0", "positive"),
        ("prior_mean = 290.0", "prior_mean = True", "finite"),
        ("prior_mean = 290.0", "prior_mean = 290.0\nprior_mean = 293", "distinct"),
        ("support=cell centre", "support=cell edge", "support"),
        (
            "convention.reference=absolute zero",
            "convention.reference=ice point",
            "convention",
        ),
        ("form=point", "form=range", "form"),
        (
            "temperature[1,type=float]",
            "temperature[1,type=float]\ntemperature[1,type=float]",
            "duplicate",
        ),
    ],
)
def test_incompatible_thermometer_inputs(example, before, after, reason):
    with pytest.raises(ValueError, match=reason):
        example["experiment"](model_from(SOURCE.replace(before, after, 1)))


def test_only_raw_layout_differs_after_removing_a_blank_line(example):
    separate = model_from(
        SOURCE.replace("sensor reading\nprior_mean", "sensor reading\n\nprior_mean")
    )
    canonical = model_from(SOURCE)
    assert compare_semantics(separate, canonical)[2] == ["raw_sections"]
    assert semantic_digest(separate) != semantic_digest(canonical)
    assert example["experiment"](separate) == example["experiment"](canonical)
