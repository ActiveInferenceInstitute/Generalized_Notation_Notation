"""Distinguish functional identity from the frozen label survey and backend scores."""

import json
from pathlib import Path

from gnn.ontology import (
    analyze_ontology_content,
    load_defined_ontology_terms,
    load_ontology_bridge,
    process_ontology,
    validate_annotations,
)

ANNOTATIONS = """## ActInfOntologyAnnotation
F=VariationalFreeEnergy
G=ExpectedFreeEnergy
J=GeneralizedFreeEnergy
"""


def test_distinct_functionals_survive_strict_processing(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    (models / "terms.md").write_text(ANNOTATIONS, encoding="utf-8")
    assert process_ontology(models, tmp_path / "out", strict_validation=True)
    result = analyze_ontology_content(ANNOTATIONS)["validation_result"]
    assert result["coverage_score"] == 1
    matched = result["matched_terms"]
    assert [matched[k]["energy_functional"]["id"] for k in "FGJ"] == [
        "term-variational-free-energy",
        "term-expected-free-energy",
        "term-generalized-free-energy",
    ]
    assert matched["J"]["ontology_status"] == "not_declared"
    assert matched["J"]["ontology_id"] is None
    assert matched["G"]["energy_functional"]["id"] == matched["G"]["ontology_id"]
    assert result["ontology_identifier_counts"]["resolved"] == 2
    assert result["ontology_identifier_counts"]["not_declared"] == 1


def test_no_inference_from_letter_sign_or_similar_names() -> None:
    rejected = ["x=neg_efe", "y=GeneralizedCoordinates", "z=FreeEnergy"]
    result = validate_annotations(
        ["F=generalizedfreeenergy", "G=HiddenState", *rejected]
    )
    assert result["invalid_annotations"] == rejected
    assert result["matched_terms"]["F"]["energy_functional"]["abbreviation"] == "GFE"
    assert "energy_functional" not in result["matched_terms"]["G"]
    conflict = validate_annotations(["J=GeneralizedFreeEnergy", "J=ExpectedFreeEnergy"])
    assert conflict["invalid_annotations"] == ["J=ExpectedFreeEnergy"]


def test_custom_vocabulary_and_bridge_remain_authoritative(tmp_path: Path) -> None:
    vocab = tmp_path / "restricted.json"
    vocab.write_text(json.dumps({"ExpectedFreeEnergy": "Policy score"}))
    assert set(load_defined_ontology_terms(vocab)) == {"ExpectedFreeEnergy"}
    assert set(load_defined_ontology_terms(search_paths=[vocab])) == {
        "ExpectedFreeEnergy"
    }
    bridge = load_ontology_bridge()
    for entry in [{}, {"id": "term-expected-free-energy", "status": "published"}]:
        result = validate_annotations(
            ["J=GeneralizedFreeEnergy"],
            ontology_bridge={**bridge, "terms": {"Generalized Free Energy": entry}},
        )
        assert result["matched_terms"]["J"]["energy_functional"]["id"] is None
