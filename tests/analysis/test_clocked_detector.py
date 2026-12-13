"""Independent integration and finite GNN checks for clocked threshold reports."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from gnn.analysis.clocked_detector import ClockedDetector
from gnn.extract import extract_to_json
from gnn.parsers import GNNParsingSystem, MarkdownGNNParser
from gnn.parsers.model_semantics import semantic_digest, semantic_projection
from gnn.parsers.system import PARSER_REGISTRY, SERIALIZER_REGISTRY

CLOCK = (0.0, 1.0, 3.0)
MODEL = Path(__file__).resolve().parents[2] / "docs/gnn/advanced/clocked_projection.md"
BINARY = tuple(itertools.product(("alarm", "silence"), repeat=2))


def _quadrature(times: tuple[float, float, float]) -> np.ndarray:
    """Integrate over X1. X0 and X2 are conditionally independent given X1."""
    nodes, weights = np.polynomial.legendre.leggauss(96)
    joint = np.zeros((2, 2, 2))
    for middle in (0, 1):
        for z, weight in zip(nodes, weights, strict=True):
            x = (1 - 2 * middle) * (z + 1) * 5
            probabilities = []
            for edge in (0, 2):
                r = 2 ** -abs(times[1] - times[edge])
                p = math.erfc(-r * x / math.sqrt(2 * (1 - r**2))) / 2
                probabilities.append((p, 1 - p))
            joint[:, middle, :] += (
                weight
                * 5
                * math.exp(-x * x / 2)
                / math.sqrt(2 * math.pi)
                * np.outer(*probabilities)
            )
    return joint


@pytest.mark.parametrize("times", [CLOCK, (2.0, 2.25, 2.5), (-8.0, -7.5, 0.5)])
def test_direct_integration_and_hidden_link(times):
    model = ClockedDetector(math.log(2), math.log(2), 2 / 3)
    signs = _quadrature(times)
    # Stationary up / down distribution and the two-state Kolmogorov solution.
    links = np.array([2 / 3, 1 / 3])

    def switch(dt):
        p = (1 - 2**-dt) / 3
        return np.array([[1 - p, p], [2 * p, 1 - 2 * p]])

    first, last = map(switch, np.diff(times))
    expected = np.zeros((4, 2, 2))
    for s, t, u, a, b in itertools.product(range(2), repeat=5):
        row = 2 * int(bool(s or a)) + int(bool(t or b))
        expected[row, u] += signs[s, t, u] * links[a] * first[a, b] * last[b]
    for pair, row in zip(BINARY, expected, strict=True):
        result = model.forecast(times, pair)
        assert result.evidence == pytest.approx(row.sum(), abs=1e-14)
        np.testing.assert_allclose(
            result.posterior, row.flatten() / row.sum(), rtol=0, atol=3e-14
        )


def test_clock_projection_survives_source_parse():
    native = MarkdownGNNParser().parse_string(MODEL.read_text(encoding="utf-8"))
    assert native.success, native.errors
    clock = json.loads(native.model.extensions["X-GNN-ClockedDetector"])
    assert clock == {
        "version": 1,
        "times": list(CLOCK),
        "signal_half_life": 1,
        "link_half_life": 1,
        "availability": 2 / 3,
    }
    model = ClockedDetector(
        math.log(2) / clock["signal_half_life"],
        math.log(2) / clock["link_half_life"],
        clock["availability"],
    )
    data = json.loads(
        extract_to_json(
            MODEL, strict_validation=True, strict_probabilities=True, on_error="raise"
        )
    )
    assert (data["num_states"], data["num_observations"], data["num_actions"]) == (
        4,
        4,
        1,
    )
    for key in "ABCD":
        assert not data["matrix_provenance"][key]["derived"]
    np.testing.assert_equal(data["B_matrix"], np.eye(4)[:, :, None])
    assert data["C_vector"] == [0] * 4
    prior = np.array(data["D_vector"])
    np.testing.assert_allclose(prior, [1 / 3, 1 / 6, 1 / 3, 1 / 6], rtol=0, atol=1e-15)
    for pair, likelihood in zip(BINARY, data["A_matrix"], strict=True):
        joint = prior * likelihood
        result = model.forecast(tuple(clock["times"]), pair)
        assert result.evidence == pytest.approx(sum(joint), abs=1e-15)
        np.testing.assert_allclose(
            result.posterior, joint / joint.sum(), rtol=0, atol=1e-15
        )


@pytest.mark.parametrize("online", [0.1, 2 / 3, 1.0])
@pytest.mark.parametrize("times", [CLOCK, (-1.0, 0.2, 0.75)])
def test_invisible_forecast_error(online, times):
    model = ClockedDetector(0.6, 0.8, online)
    distance = 0.0
    for pair in BINARY:
        exact = model.forecast(times, pair)
        reduced = model.forecast(times, pair, law="sign_chain")
        assert exact.evidence == pytest.approx(reduced.evidence, abs=1e-15)
        distance += (
            0.5
            * exact.evidence
            * sum(
                abs(x - y)
                for x, y in zip(exact.posterior, reduced.posterior, strict=True)
            )
        )
    a, b = np.diff(times)

    def c(h):
        return 2 / math.pi * math.asin(math.exp(-0.6 * h))

    assert distance > 0
    assert distance == pytest.approx(online * (c(a + b) - c(a) * c(b)) / 2, abs=1e-15)


def test_no_attempt_erasure_diagnosed_loss_and_unexplained_silence():
    model = ClockedDetector(math.log(2), math.log(2), 2 / 3)
    idle = model.forecast(CLOCK, ("idle", "idle"))
    erased = model.forecast(CLOCK, ("erased", "idle"))
    outage = model.forecast(CLOCK, ("outage", "idle"))
    silence = model.forecast(CLOCK, ("silence", "idle"))
    assert idle == erased
    assert idle.evidence == pytest.approx(1)
    assert idle.online == pytest.approx(2 / 3)
    assert idle.alarm == pytest.approx(1 / 3)
    assert outage.positive == pytest.approx(0.5)
    assert outage.online == pytest.approx(7 / 12)
    assert outage.evidence == pytest.approx(1 / 3)
    assert silence.evidence == pytest.approx(2 / 3)
    assert silence.positive < 0.5
    assert outage.online < silence.online < idle.online
    assert not math.isclose(silence.alarm, silence.positive * silence.online)
    for first in ("idle", "erased", "alarm", "outage", "silence"):
        hidden = model.forecast(CLOCK, (first, "erased"))
        assert hidden == model.forecast(CLOCK, (first, "idle"))
        mixture = np.zeros(4)
        for second in ("alarm", "silence"):
            result = model.forecast(CLOCK, (first, second))
            mixture += result.evidence * np.array(result.posterior)
        np.testing.assert_allclose(
            mixture, hidden.evidence * np.array(hidden.posterior), rtol=0, atol=1e-15
        )


def test_rates_schedule_and_impossible_data():
    for bad in (True, -1, 0, float("inf"), float("nan"), "0.2"):
        with pytest.raises(ValueError):
            ClockedDetector(bad, 1, 0.2)
        with pytest.raises(ValueError):
            ClockedDetector(1, bad, 0.2)
    for bad in (False, -0.1, 1.1, float("nan"), "0.1"):
        with pytest.raises(ValueError):
            ClockedDetector(1, 1, bad)
    model = ClockedDetector(1, 1, 0)
    for times in ((0, 0, 2), (0, 3, 2), (0, 1, float("inf")), (0, 1), (0, True, 2)):
        with pytest.raises(ValueError):
            model.forecast(times, ("idle", "idle"))
    for data in (
        ("silence",),
        ("idle", "absent"),
        ("alarm", "idle"),
        ("idle", "alarm"),
    ):
        with pytest.raises(ValueError):
            model.forecast(CLOCK, data)
    with pytest.raises(ValueError):
        model.forecast(CLOCK, ("idle", "idle"), law="unknown")
    with pytest.raises(ValueError):
        ClockedDetector(1, 1, 1).forecast(CLOCK, ("outage", "idle"))
    assert model.forecast(CLOCK, ("silence", "silence")).positive == pytest.approx(0.5)


def test_short_and_long_gaps():
    model = ClockedDetector(1, 1, 1)
    near = model.forecast((0, 1e-20, 2e-20), ("alarm", "silence"))
    assert near.evidence == pytest.approx(
        math.sqrt(2e-20) / (2 * math.pi), rel=1e-12, abs=0
    )
    away = model.forecast((-1e5, 0, 1e5), ("alarm", "silence"))
    assert away.positive == pytest.approx(0.5)
    assert away.evidence == pytest.approx(0.25)


@pytest.mark.parametrize("fmt", SERIALIZER_REGISTRY, ids=lambda fmt: fmt.value)
def test_private_clock_can_coexist_with_a_legacy_heading(fmt):
    """Compare quantities used in the query. Raw formatting is format-specific."""
    text = MODEL.read_text(encoding="utf-8").replace(
        "## ActInfOntologyAnnotation",
        "## BoundaryAnnotation\n\nLegacy prose with μ.\n\n## ActInfOntologyAnnotation",
    )
    source = MarkdownGNNParser().parse_string(text)
    assert source.success, source.errors
    model = source.model
    shifted = MarkdownGNNParser().parse_string(
        text.replace('"times": [0, 1, 3]', '"times": [0, 1, 4]')
    )
    assert shifted.success
    assert semantic_digest(model) != semantic_digest(shifted.model)
    assert model.extensions["BoundaryAnnotation"] == "Legacy prose with μ."
    system = GNNParsingSystem()
    registered = system.parse_string(system.serialize(model, fmt), fmt)
    direct = PARSER_REGISTRY[fmt]().parse_string(
        SERIALIZER_REGISTRY[fmt]().serialize(model)
    )
    original = semantic_projection(model)
    for restored in (registered, direct):
        assert restored.success and restored.model is not None, restored.errors
        assert restored.model.extensions == model.extensions
        projected = semantic_projection(restored.model)
        assert projected["variables"] == original["variables"]
        assert projected["connections"] == original["connections"]
        for field, keys in (
            ("parameters", ("name", "value", "section")),
            ("ontology_mappings", ("variable_name", "ontology_term")),
            ("equations", ("content", "format")),
        ):
            for old, new in zip(original[field], projected[field], strict=True):
                assert all(old[key] == new[key] for key in keys)
