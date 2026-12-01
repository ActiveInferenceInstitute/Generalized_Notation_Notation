"""Model-kind leaf: one detector, reachable without the render stack.

``gnn.extract.model_kinds`` owns the taxonomy and detection;
``gnn.render.pomdp_contract`` re-exports it. A ``gnn.extract`` payload
classifies exactly like the state space it was serialised from.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn.extract.model_kinds import (
    MODEL_KIND_PRECEDENCE,
    ModelKind,
    detect_model_kind,
    detect_pomdp_space_model_kinds,
    extraction_spec_view,
    model_kinds_from_extraction,
)
from gnn.extract.pomdp_extractor import extract_pomdp_from_file

REPO = Path(__file__).resolve().parents[2]
CORPUS = sorted(
    path
    for path in (REPO / "input" / "gnn_files").rglob("*.md")
    if path.name not in {"README.md", "INDEX.md", "AGENTS.md"}
)


def test_precedence_covers_every_kind_once() -> None:
    assert sorted(kind.value for kind in MODEL_KIND_PRECEDENCE) == sorted(
        kind.value for kind in ModelKind
    )
    assert len(set(MODEL_KIND_PRECEDENCE)) == len(MODEL_KIND_PRECEDENCE)


@pytest.mark.parametrize("path", CORPUS, ids=lambda path: path.stem)
def test_extraction_payload_classifies_like_its_state_space(path: Path) -> None:
    state, problems = extract_pomdp_from_file(
        path, strict_validation=False, on_error="collect"
    )
    if state is None:
        # Not a POMDP state space: the extractor must say why.
        assert problems, path
        return
    payload = state.to_dict()
    assert payload["gnn_section"] == state.gnn_section
    assert model_kinds_from_extraction(payload) == detect_pomdp_space_model_kinds(state)


def test_corpus_is_classified() -> None:
    assert len(CORPUS) >= 10


def test_section_override_and_absent_fields() -> None:
    payload = {"initial_parameterization": {"A": [[1.0]], "B": [[[1.0]]]}}
    assert model_kinds_from_extraction(payload) == frozenset({ModelKind.FLAT})
    assert model_kinds_from_extraction(
        payload, gnn_section="HierarchicalPOMDP"
    ) == frozenset({ModelKind.HIERARCHICAL})
    assert model_kinds_from_extraction({}) == frozenset({ModelKind.STRUCTURAL})


def test_view_ignores_the_extractor_model_kind_stamp() -> None:
    payload = {
        "model_kind": "structural",
        "initial_parameterization": {"A": [[1.0]], "D": [1.0]},
        "gnn_section": "ActInfPOMDP",
    }
    view = extraction_spec_view(payload)
    assert "model_kind" not in view
    assert detect_model_kind(view) is ModelKind.FLAT


def test_view_tolerates_malformed_containers() -> None:
    view = extraction_spec_view(
        {"initial_parameterization": None, "model_parameters": 3, "matrices": []}
    )
    assert view["initialparameterization"] == {}
    assert view["model_parameters"] == {}
    assert view["structured_pomdp"] == {"matrices": {}}
