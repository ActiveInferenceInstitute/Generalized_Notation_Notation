"""Markdown parser: symbolic StepSize and ``#`` comments in ontology mappings."""

from __future__ import annotations

from pathlib import Path

from gnn.parsers.markdown_parser import MarkdownGNNParser
from gnn.parsers.markdown_serializer import MarkdownSerializer

ROOT = Path(__file__).resolve().parents[2]

_MODEL = """## GNNVersionAndFlags
GNN v1

## ModelName
Comment probe

## StateSpaceBlock
s[2,1,type=float]
A[2,2,type=float]

## Connections
s-A

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=10
StepSize={step}

## ActInfOntologyAnnotation
A=LikelihoodMatrix   # the likelihood
s=HiddenState ### legacy marker
"""


def _parse(step: str = "dt"):  # type: ignore[no-untyped-def]
    result = MarkdownGNNParser().parse_string(_MODEL.format(step=step))
    assert result.success, result.errors
    return result.model


def test_symbolic_step_size_keeps_the_time_section() -> None:
    model = _parse("dt")
    time = model.time_specification
    assert time is not None
    assert time.time_type == "Dynamic"
    assert time.horizon == 10
    assert time.step_size is None
    assert "StepSize=dt" in time.metadata["source_declarations"]


def test_numeric_step_size_is_still_a_float() -> None:
    time = _parse("0.5").time_specification
    assert time is not None and time.step_size == 0.5


def test_ontology_inline_comments_are_descriptions_not_terms() -> None:
    mappings = {m.variable_name: m for m in _parse().ontology_mappings}
    assert mappings["A"].ontology_term == "LikelihoodMatrix"
    assert mappings["A"].description == "the likelihood"
    assert mappings["s"].ontology_term == "HiddenState"
    assert mappings["s"].description == "legacy marker"


def test_shipped_exemplar_ontology_terms_have_no_comment_text() -> None:
    path = ROOT / "input" / "gnn_files" / "discrete" / "actinf_pomdp_agent.md"
    result = MarkdownGNNParser().parse_file(str(path))
    assert result.success
    terms = [m.ontology_term for m in result.model.ontology_mappings]
    assert "PolicyVector" in terms
    assert not any("#" in term for term in terms)


def test_round_trip_preserves_symbolic_step_and_descriptions() -> None:
    model = _parse("dt")
    text = MarkdownSerializer().serialize(model)
    assert "StepSize=dt" in text
    restored = MarkdownGNNParser().parse_string(text)
    assert restored.success, restored.errors
    again = {m.variable_name: m for m in restored.model.ontology_mappings}
    assert again["A"].ontology_term == "LikelihoodMatrix"
    assert again["A"].description == "the likelihood"
