"""Verify the finite sign experiment against the continuous sensor analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from gnn.analysis.threshold_sensor import compare_sign_plans
from gnn.extract import extract_to_json
from gnn.ontology.processor import validate_annotations

_GUIDES = Path(__file__).resolve().parents[2] / "docs" / "gnn" / "advanced"
_PLANS = ("AA", "AB", "BA", "BB")
_IDS = {
    "A": "term-likelihood",
    "B": "term-transition",
    "C": "term-preference",
    "D": "term-prior",
    "s": "term-hidden-state",
    "o": "term-observation",
    "u": "term-action",
}


@pytest.mark.parametrize("plan", _PLANS)
def test_joint_sign_projection(plan: str) -> None:
    model = _GUIDES / ("sign_" + plan.lower() + ".md")
    annotations = (
        model.read_text(encoding="utf-8")
        .split("## ActInfOntologyAnnotation\n")[1]
        .split("## ")[0]
    )
    tags = [line.strip() for line in annotations.splitlines() if line.strip()]
    terms = validate_annotations(tags)
    assert not terms["invalid_annotations"]
    assert len(tags) == len(_IDS)
    assert {
        key: row["ontology_id"]
        for key, row in terms["matched_terms"].items()
        if row["ontology_status"] == "resolved"
    } == _IDS

    data = json.loads(
        extract_to_json(
            model, strict_validation=True, strict_probabilities=True, on_error="raise"
        )
    )
    assert "status" not in data
    assert data["model_name"] == "Joint binary reports with plan " + plan
    assert (data["num_states"], data["num_observations"], data["num_actions"]) == (
        2,
        4,
        1,
    )
    for key in "ABCD":
        source = data["matrix_provenance"][key]
        assert source["source"] == "InitialParameterization"
        assert not source["derived"]
    assert data["B_matrix"] == [[[1], [0]], [[0], [1]]]
    assert data["C_vector"] == [0] * 4
    prior = data["D_vector"]
    assert prior == [0.5, 0.5]

    reference = compare_sign_plans(
        (1 / math.sqrt(3), 1.0),
        repeat_correlation=0.75,
        prior=(0.05, 0.40, 0.25, 0.30),
        precision=1,
    ).plans[_PLANS.index(plan)]
    # Recover gain from the posterior on S for each joint report.
    # Separately, compute G as risk to uniform preferences plus ambiguity.
    gain = risk = ambiguity = 0.0
    for i, row in enumerate(data["A_matrix"]):
        assert row == pytest.approx(
            [reference.given_positive[i], reference.given_positive[3 - i]],
            abs=2e-14,
            rel=0,
        )
        joint = [a * d for a, d in zip(row, prior, strict=True)]
        mass = math.fsum(joint)
        posterior = [j / mass for j in joint]
        gain += mass * math.fsum(
            q * math.log(q / d) for q, d in zip(posterior, prior, strict=True)
        )
        risk += mass * math.log(4 * mass)
        ambiguity -= math.fsum(j * math.log(a) for j, a in zip(joint, row, strict=True))
    assert gain == pytest.approx(reference.information, abs=2e-14, rel=0)
    assert risk + ambiguity == pytest.approx(reference.cost, abs=2e-14, rel=0)
