"""Check an opt-in consumer and the reference measure in one Gaussian update."""

import json
import logging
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


def _check_step7(example, tmp_path, name, calculation):
    from gnn.export import process_export
    from gnn.export.registry import get_export_registry
    from gnn.processing.multi_format_processor import process_gnn_multi_format

    inputs = tmp_path / "models"
    inputs.mkdir()
    source = (ROOT / f"{name}.md").read_text(encoding="utf-8")
    (inputs / f"{name}.md").write_text(source, encoding="utf-8")
    model = model_from(source)
    original = semantic_digest(model)
    reopen = example["reopen_export"]
    registry = get_export_registry()
    formats = sorted(set(registry) - {"geo_infer"})
    assert process_gnn_multi_format(
        inputs, tmp_path, logging.getLogger(__name__), workers=1
    )
    exports = tmp_path / "7_export_output"
    assert process_export(inputs, exports, formats=formats)
    for kind in formats:
        path = exports / name / f"{name}_{kind}{registry[kind]['extension']}"
        assert path.is_file()
        if kind not in {"json", "xml", "pickle", "dsl"}:
            with pytest.raises(ValueError, match="requires a Step 7"):
                reopen(model, path)
            continue
        restored = reopen(model, path)
        assert semantic_digest(restored) == original
        assert example[calculation](restored) == example[calculation](model)

        # A valid export from another report cannot stand in for this one.
        transitions = {
            "temperature": ("form=point", "form=interval"),
            "interval": ("form=interval", "form=point"),
            "threshold": ("convention.bin=at-or-above", "convention.bin=centred"),
        }
        for old, new in (("reading: unit=K", "reading: unit=degC"), transitions[name]):
            assert source.count(old) == 1
            changed = model_from(source.replace(old, new))
            assert semantic_digest(changed) != original
            with pytest.raises(ValueError, match="changed"):
                reopen(changed, path)
    assert semantic_digest(model) == original
    with pytest.raises(ValueError, match="requires a Step 7"):
        reopen(model, tmp_path / "model.geo-infer.json")
    with pytest.raises(ValueError, match="missing private"):
        reopen(
            model_from(source.replace("TrialV1", "TrialV2")),
            exports / name / f"{name}_json.json",
        )

    # Repeated XML sections must fail before converting their names to a dict.
    xml = (exports / name / f"{name}_xml.xml").read_text(encoding="utf-8")
    repeated = tmp_path / "duplicate.xml"
    repeated.write_text(
        xml.replace("<sections>", '<sections><section name="BoundaryAnnotation"/>'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repeated field"):
        reopen(model, repeated)
    repeated.write_text(
        xml.replace("</sections>", "</sections><sections/>"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="one GNN section list"):
        reopen(model, repeated)

    for kind in ("dsl", "xml"):
        original_text = (exports / name / f"{name}_{kind}.{kind}").read_text(
            encoding="utf-8"
        )
        altered = tmp_path / f"changed.{kind}"
        altered.write_text(
            original_text.replace("instrument=R1", "instrument=R2"), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="changed"):
            reopen(model, altered)

    # The JSON writer contains two representations. Discarding either
    # copy of the annotation must fail even when the other is still intact.
    payload = json.loads((exports / name / f"{name}_json.json").read_bytes())
    altered = tmp_path / "incomplete.json"
    for field in ("extensions", "raw_sections"):
        data = {**payload, field: dict(payload[field])}
        del data[field][example["HEADING"]]
        altered.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="missing"):
            reopen(model, altered)

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(
        '{"extensions": {},' + json.dumps(payload)[1:], encoding="utf-8"
    )
    with pytest.raises(ValueError, match="repeated field"):
        reopen(model, duplicate)
    # Even opaque, unversioned declarations must survive the opt-in trial.
    opaque = tmp_path / "missing-legacy.json"
    del payload["extensions"]["BoundaryAnnotation"]
    opaque.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="missing extensions"):
        reopen(model, opaque)


@pytest.mark.parametrize(
    ("report", "calculation"),
    [
        ("temperature", "experiment"),
        ("interval", "interval_experiment"),
        ("threshold", "threshold_experiment"),
    ],
)
@pytest.mark.parametrize(
    "fmt",
    [
        *(pytest.param(fmt, id=fmt.value) for fmt in SERIALIZER_REGISTRY),
        pytest.param(None, id="step7"),
    ],
)
def test_private_trial_transport(example, fmt, report, calculation, tmp_path):
    if fmt is None:
        _check_step7(example, tmp_path, report, calculation)
        return
    authored = (ROOT / f"{report}.md").read_text(encoding="utf-8")
    system = GNNParsingSystem()
    digests = {}
    for unit in ("K", "degC"):
        source = authored.replace("reading: unit=K", "reading: unit=" + unit)
        model = model_from(source)
        original = semantic_digest(model)
        if unit == "degC":
            assert original != semantic_digest(model_from(authored))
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
                assert example[calculation](result.model) == example[calculation](model)
            else:
                with pytest.raises(ValueError, match="unit"):
                    example[calculation](result.model)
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


def interval_source():
    return (ROOT / "interval.md").read_text(encoding="utf-8")


def _resolved_reading(source, z, sigma):
    # These distinct temperatures round to the same absolute °F coordinate.
    # Powers of two make the standardized residual exact in the source units.
    y = 1.0 + z * sigma
    assert (y - 1.0) / sigma == z
    return model_from(
        source.replace("prior_mean = 290.0", "prior_mean = 1.0")
        .replace("prior_variance = 4.0", f"prior_variance = {sigma**2 / 2}")
        .replace("noise_variance = 1.0", f"noise_variance = {sigma**2 / 2}")
        .replace("observed = 292.0", f"observed = {y}")
        .replace("half_width = 0.5", f"half_width = {sigma / 2}")
    )


@pytest.mark.parametrize("z", [-5, 1, 5])
def test_point_score_survives_large_coordinate_offset(example, z):
    sigma = 2.0**-48
    model = _resolved_reading(SOURCE, z, sigma)
    updates = example["experiment"](model)
    expected_kl = (math.log(2) - 0.5 + z**2 / 2) / 2
    for result, scale in zip(updates, (1.0, 1.8), strict=True):
        assert result.kl == pytest.approx(expected_kl, abs=1e-13)
        assert result.variance == pytest.approx(
            (scale * sigma) ** 2 / 4, rel=1e-13, abs=0
        )
        assert result.vfe == pytest.approx(
            math.log(scale * sigma) + (math.log(2 * math.pi) + z**2) / 2, abs=1e-13
        )


@pytest.mark.parametrize("z", [-5, 1, 5])
def test_bin_score_survives_large_coordinate_offset(example, z):
    sigma = 2.0**-48
    model = _resolved_reading(interval_source(), z, sigma)
    updates = example["interval_experiment"](model)
    # Independently integrate the unit-width bin in standardized coordinates.
    n = 4096
    points = [z - 0.5 + i / n for i in range(n + 1)]
    weights = [
        (1 if i in (0, n) else 4 if i % 2 else 2) * math.exp(-0.5 * x**2)
        for i, x in enumerate(points)
    ]
    pairs = list(zip(points, weights, strict=True))
    total = math.fsum(weights)
    mass = total / (3 * n * math.sqrt(2 * math.pi))
    mean = math.fsum(x * w for x, w in pairs) / total
    variance = math.fsum((x - mean) ** 2 * w for x, w in pairs) / total
    for result, scale in zip(updates, (1.0, 1.8), strict=True):
        assert result.mass == pytest.approx(mass, rel=1e-12, abs=0)
        assert result.vfe == pytest.approx(-math.log(mass), abs=1e-12)
        assert result.variance == pytest.approx(
            (scale * sigma) ** 2 * (1 + variance) / 4, rel=1e-12, abs=0
        )


def test_bin_posterior_against_integrated_likelihood(example):
    model = model_from(interval_source())
    kelvin, fahrenheit = example["interval_experiment"](model)
    point, _ = example["experiment"](model_from(SOURCE))
    # Integrate p(x) times P(lower <= Y < upper | x) over the latent state.
    # This route never forms the moments of a truncated predictive normal.
    dx = 0.002
    points = [270 + dx * (i + 0.5) for i in range(20000)]
    weights = [
        math.exp(-((x - 290) ** 2) / 8)
        / math.sqrt(8 * math.pi)
        * (math.erf((292.5 - x) / math.sqrt(2)) - math.erf((291.5 - x) / math.sqrt(2)))
        / 2
        for x in points
    ]
    z = math.fsum(weights)
    mean = math.fsum(x * w for x, w in zip(points, weights, strict=True)) / z
    variance = (
        math.fsum((x - mean) ** 2 * w for x, w in zip(points, weights, strict=True)) / z
    )
    assert kelvin.mean == pytest.approx(mean, abs=1e-11)
    assert kelvin.variance == pytest.approx(variance, abs=1e-11)
    assert kelvin.mass == pytest.approx(z * dx, abs=1e-13)
    assert kelvin.vfe == pytest.approx(-math.log(z * dx), abs=1e-12)
    assert kelvin.mass == pytest.approx(point.mass, abs=1e-13)
    assert kelvin.variance > point.variance
    assert kelvin.mean < point.mean
    assert fahrenheit.mean == pytest.approx(1.8 * (mean - 273.15) + 32, abs=1e-11)
    assert fahrenheit.variance == pytest.approx(1.8**2 * variance, abs=1e-11)
    assert fahrenheit.vfe == pytest.approx(kelvin.vfe, abs=1e-12)


def test_bin_refinement_recovers_coarse_posterior(example):
    def bin_at(centre, half_width):
        doc = (
            interval_source()
            .replace("292.0", str(centre))
            .replace("half_width = 0.5", f"half_width = {half_width}")
        )
        return example["interval_experiment"](model_from(doc))[0]

    whole = bin_at(292.0, 0.5)
    left, right = bin_at(291.75, 0.25), bin_at(292.25, 0.25)
    assert whole.mass == pytest.approx(left.mass + right.mass, abs=1e-13)
    w = left.mass / whole.mass
    assert whole.mean == pytest.approx(w * left.mean + (1 - w) * right.mean, abs=1e-11)
    within = w * left.variance + (1 - w) * right.variance
    between = w * (1 - w) * (left.mean - right.mean) ** 2
    assert between > 0
    assert whole.variance == pytest.approx(within + between, abs=1e-11)


@pytest.mark.parametrize("fmt", SERIALIZER_REGISTRY, ids=lambda fmt: fmt.value)
def test_interval_round_trip_and_form_mismatch(example, fmt):
    system = GNNParsingSystem()
    source = interval_source()
    model = model_from(source)
    expected = example["interval_experiment"](model)
    for form in ("interval", "point"):
        current = model_from(source.replace("form=interval", f"form={form}"))
        direct = PARSER_REGISTRY[fmt]().parse_string(
            SERIALIZER_REGISTRY[fmt]().serialize(current)
        )
        registered = system.parse_string(system.serialize(current, fmt), fmt)
        for result in (direct, registered):
            assert result.success and result.model is not None, result.errors
            assert result.model.extensions == current.extensions
            assert set(compare_semantics(current, result.model)[2]) <= {"raw_sections"}
            if form == "interval":
                assert example["interval_experiment"](result.model) == expected
            else:
                assert semantic_digest(result.model) != semantic_digest(model)
                with pytest.raises(ValueError, match="form"):
                    example["interval_experiment"](result.model)
            with pytest.raises(ValueError, match="form|distinct"):
                example["experiment"](result.model)


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        ("half_width = 0.5", "half_width = 0", "positive"),
        ("half_width = 0.5", "half_width = -0.5", "positive"),
        ("half_width = 0.5", "half_width = True", "finite"),
        ("half_width = 0.5", "half_width = 0.00001", "supported"),
        ("observed = 292.0", "observed = 400.0", "supported"),
        ("half_width[1", "half_width[2", "scalar"),
        ("convention.bin=centred", "convention.bin=lower edge", "bin"),
        ("reading: unit=K", "reading: unit=degC", "unit"),
        ("form=interval", "form=range", "form"),
    ],
)
def test_incompatible_interval(example, before, after, reason):
    source = interval_source()
    assert before in source
    with pytest.raises(ValueError, match=reason):
        example["interval_experiment"](model_from(source.replace(before, after, 1)))


def test_equal_mass_bins_can_select_opposite_updates(example):
    def report(y):
        doc = interval_source().replace("observed = 292.0", f"observed = {y}")
        return example["interval_experiment"](model_from(doc))[0]

    low, high = report(278.0), report(302.0)
    assert low.mean < 290 < high.mean
    assert low.mean + high.mean == pytest.approx(580, abs=1e-12)
    assert low.variance == pytest.approx(high.variance, abs=1e-12)
    assert low.mass == pytest.approx(high.mass, rel=1e-12, abs=0)
    # Independent tail integral in standard units.
    x = 11.5 / math.sqrt(5)
    dx = 1 / (math.sqrt(5) * 20000)
    integral = math.fsum(
        math.exp(-0.5 * (x + (i + 0.5) * dx) ** 2) for i in range(20000)
    )
    assert high.mass == pytest.approx(
        dx * integral / math.sqrt(2 * math.pi), rel=1e-9, abs=0
    )


@pytest.mark.parametrize(
    ("centre", "half_width"),
    [(295.9989, 0.0005001), (284.0011, 0.0005001), (295.86, 0.125), (290.0, 0.001)],
)
def test_narrow_bin_moments_in_both_coordinates(example, centre, half_width):
    # Predictive variance is one. A low noise floor exposes cancellation in
    # E[Z²] - E[Z]² when only a narrow interval near six sigma was observed.
    p, r = 0.999999999999, 0.000000000001
    source = (
        interval_source()
        .replace("prior_variance = 4.0", "prior_variance = 0.999999999999")
        .replace("noise_variance = 1.0", "noise_variance = 0.000000000001")
        .replace("observed = 292.0", f"observed = {centre}")
        .replace("half_width = 0.5", f"half_width = {half_width}")
    )
    kelvin, fahrenheit = example["interval_experiment"](model_from(source))

    # Independent Simpson integral of density and conditional moments. Keep
    # the small offsets separate from the roughly 290 K absolute temperature.
    n = 1024
    delta = centre - 290
    offsets = [half_width * (2 * i - n) / n for i in range(n + 1)]
    weights = [
        (1 if i in (0, n) else 4 if i % 2 else 2) * math.exp(-0.5 * (delta + u) ** 2)
        for i, u in enumerate(offsets)
    ]
    total = math.fsum(weights)
    mass = total * 2 * half_width / (3 * n * math.sqrt(2 * math.pi))
    pairs = list(zip(offsets, weights, strict=True))
    mean_offset = math.fsum(w * u for u, w in pairs) / total
    mean = 290 + p * (delta + mean_offset)
    variance = (
        p * r + p**2 * math.fsum(w * (u - mean_offset) ** 2 for u, w in pairs) / total
    )
    for result, scale in [(kelvin, 1.0), (fahrenheit, 1.8)]:
        assert result.variance / scale**2 == pytest.approx(variance, rel=5e-11, abs=0)
        assert result.mass == pytest.approx(mass, rel=2e-12, abs=0)
        assert result.vfe == pytest.approx(-math.log(mass), abs=2e-12)
    assert kelvin.mean == pytest.approx(mean, abs=1e-12)
    assert fahrenheit.mean == pytest.approx(1.8 * (mean - 273.15) + 32, abs=1e-12)


def _point_model(p, r, y):
    return model_from(
        SOURCE.replace("prior_variance = 4.0", f"prior_variance = {p}")
        .replace("noise_variance = 1.0", f"noise_variance = {r}")
        .replace("observed = 292.0", f"observed = {y}")
    )


def test_point_comparison_interval_in_opposite_tails(example):
    # Integrate the positive density directly without subtracting CDFs.
    n = 4096
    integral = math.fsum(
        (1 if i in (0, n) else 4 if i % 2 else 2) * math.exp(-0.5 * (8.5 + i / n) ** 2)
        for i in range(n + 1)
    )
    expected = integral / (3 * n * math.sqrt(2 * math.pi))
    for y in (281.0, 299.0):
        kelvin, fahrenheit = example["experiment"](_point_model(0.5, 0.5, y))
        for update in (kelvin, fahrenheit):
            assert update.mass == pytest.approx(expected, rel=1e-12, abs=0)
        # The score is still the point surprisal, not the comparison bin's.
        assert kelvin.vfe == pytest.approx(
            0.5 * (math.log(2 * math.pi) + 81), rel=1e-14
        )
        assert fahrenheit.vfe - kelvin.vfe == pytest.approx(math.log(1.8), abs=1e-12)


def test_weak_observation_retains_posterior_information(example):
    from decimal import Decimal, localcontext

    with localcontext() as context:
        context.prec = 60
        p = Decimal("1e-8")
        expected = float(((1 + p).ln() - p / (1 + p)) / 2)
    for update in example["experiment"](_point_model(1e-8, 1.0, 290.0)):
        assert update.kl == pytest.approx(expected, rel=1e-14, abs=0)


def test_large_variances_keep_finite_point_evidence(example):
    # Scaling stress only. The unit-width comparison is almost flat on this scale.
    for update, scale in zip(
        example["experiment"](_point_model(1e156, 1e156, 292.0)),
        (1.0, 1.8),
        strict=True,
    ):
        assert update.variance == pytest.approx(scale**2 * 5e155, rel=1e-14)
        assert update.kl == pytest.approx((math.log(2) - 0.5) / 2, rel=1e-14)
        assert update.vfe == pytest.approx(math.log(scale * math.sqrt(4e156 * math.pi)))
        assert update.mass == pytest.approx(
            1 / math.sqrt(4e156 * math.pi), rel=1e-14, abs=0
        )


@pytest.mark.parametrize("bin_kind", ["centred", "below", "at-or-above"])
def test_point_cannot_declare_a_bin(example, bin_kind):
    model = model_from(
        SOURCE.replace("form=point", f"form=point; convention.bin={bin_kind}")
    )
    old = semantic_digest(model)
    with pytest.raises(ValueError, match="point.*bin"):
        example["experiment"](model)
    assert semantic_digest(model) == old


def _threshold_source(side="at-or-above", value=292.0):
    return (
        (ROOT / "threshold.md")
        .read_text(encoding="utf-8")
        .replace("convention.bin=at-or-above", f"convention.bin={side}")
        .replace("threshold = 292.0", f"threshold = {value}")
    )


@pytest.mark.parametrize("side", ["below", "at-or-above"])
def test_threshold_conditions_on_the_event_not_the_cut_point(example, side):
    model = model_from(_threshold_source(side))
    kelvin, fahrenheit = example["threshold_experiment"](model)
    # Integrate the conditional alarm probability over the prior state.
    # This route never uses a truncated predictive distribution.
    dx = 0.002
    samples = [270 + dx * (i + 0.5) for i in range(20000)]
    direction = 1 if side == "at-or-above" else -1
    weights = [
        math.exp(-((x - 290) ** 2) / 8)
        / math.sqrt(8 * math.pi)
        * 0.5
        * math.erfc(direction * (292 - x) / math.sqrt(2))
        for x in samples
    ]
    total = math.fsum(weights)
    pairs = list(zip(samples, weights, strict=True))
    mean = math.fsum(x * w for x, w in pairs) / total
    variance = math.fsum((x - mean) ** 2 * w for x, w in pairs) / total
    for result, scale, offset in [(kelvin, 1, 0), (fahrenheit, 1.8, 32 - 1.8 * 273.15)]:
        assert result.mass == pytest.approx(dx * total, abs=1e-13)
        assert result.vfe == pytest.approx(-math.log(dx * total), abs=1e-12)
        assert result.mean == pytest.approx(scale * mean + offset, abs=1e-11)
        assert result.variance == pytest.approx(scale**2 * variance, abs=1e-11)
    if side == "at-or-above":
        point, _ = example["experiment"](model_from(SOURCE))
        assert kelvin.mean > point.mean
        assert kelvin.variance > point.variance


@pytest.mark.parametrize("threshold", [280.0, 290.0, 292.0, 300.0])
def test_threshold_recombination_and_squared_error_reduction(example, threshold):
    low, high = [
        example["threshold_experiment"](model_from(_threshold_source(side, threshold)))[
            0
        ]
        for side in ("below", "at-or-above")
    ]
    assert low.mass + high.mass == pytest.approx(1, abs=1e-15)
    assert low.mean < 290 < high.mean
    assert low.mass * low.mean + high.mass * high.mean == pytest.approx(290, abs=1e-12)
    within = low.mass * low.variance + high.mass * high.variance
    between = low.mass * high.mass * (high.mean - low.mean) ** 2
    assert within + between == pytest.approx(4, abs=1e-12)
    full_reduction = 4 - 4 / 5
    assert 0 < between < full_reduction
    if threshold == 290:
        assert between / full_reduction == pytest.approx(2 / math.pi, abs=1e-13)
        assert low.vfe == high.vfe == pytest.approx(math.log(2), abs=1e-14)


def test_threshold_rare_complement_preserves_small_surprisal(example):
    def evaluate(side):
        src = _threshold_source(side, 296.0).replace(
            "prior_variance = 4.0", "prior_variance = 0.5"
        )
        src = src.replace("noise_variance = 1.0", "noise_variance = 0.5")
        return example["threshold_experiment"](model_from(src))[0]

    rare, likely = evaluate("at-or-above"), evaluate("below")
    assert rare.mass == pytest.approx(9.86587645037698e-10, rel=2e-14, abs=0)
    assert likely.vfe == pytest.approx(-math.log1p(-rare.mass), rel=1e-14, abs=0)


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        ("; convention.bin=at-or-above", "", "threshold bin"),
        ("at-or-above", "centred", "threshold bin"),
        ("at-or-above", "above-or-below", "threshold bin"),
        ("form=interval", "form=point", "form"),
        ("threshold", "observed", "distinct"),
        ("threshold[1", "threshold[2", "scalar"),
        ("threshold = 292.0", "threshold = 310.0", "supported"),
        ("threshold = 292.0", "threshold = False", "finite"),
    ],
)
def test_threshold_rejects_incompatible_reports(example, before, after, reason):
    source = _threshold_source()
    assert before in source
    with pytest.raises(ValueError, match=reason):
        example["threshold_experiment"](model_from(source.replace(before, after)))


@pytest.mark.parametrize("fmt", SERIALIZER_REGISTRY, ids=lambda fmt: fmt.value)
def test_threshold_side_is_required_on_both_routes(example, fmt):
    system = GNNParsingSystem()
    digests = [set(), set()]
    for side in ("below", "at-or-above"):
        source = _threshold_source(side)
        model = model_from(source)
        expected = example["threshold_experiment"](model)
        missing = model_from(source.replace(f"; convention.bin={side}", ""))
        for current in (model, missing):
            direct = PARSER_REGISTRY[fmt]().parse_string(
                SERIALIZER_REGISTRY[fmt]().serialize(current)
            )
            registered = system.parse_string(system.serialize(current, fmt), fmt)
            for idx, result in enumerate((direct, registered)):
                assert result.success and result.model is not None, result.errors
                assert result.model.extensions == current.extensions
                assert set(compare_semantics(current, result.model)[2]) <= {
                    "raw_sections"
                }
                for other in ("experiment", "interval_experiment"):
                    with pytest.raises(ValueError, match="form|bin"):
                        example[other](result.model)
                if current is model:
                    digests[idx].add(semantic_digest(result.model))
                    assert example["threshold_experiment"](result.model) == expected
                else:
                    with pytest.raises(ValueError, match="threshold bin"):
                        example["threshold_experiment"](result.model)
    assert [len(values) for values in digests] == [2, 2]
