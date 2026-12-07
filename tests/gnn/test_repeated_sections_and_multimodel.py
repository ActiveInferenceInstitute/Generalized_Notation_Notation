"""Repeated sections and multi-model files are explicit, not silent (core-026)."""

from __future__ import annotations

from gnn.multimodel.multimodel import split_models as multimodel_split
from gnn.operations.commands import run_validation_checks
from gnn.parsers.markdown_parser import MarkdownGNNParser
from gnn.parsers.model_blocks import split_models

_MODEL = """## GNNSection
{name}

## ModelName
{name}

## StateSpaceBlock
A[2,2,type=float]
s[2,1,type=float]
o[2,1,type=float]

## Connections
s>A
A>o

## InitialParameterization
A={{(0.9, 0.1), (0.1, 0.9)}}

## Footer
{name}
"""


def test_repeated_section_is_merged_with_a_warning() -> None:
    content = (
        _MODEL.format(name="One") + "\n## InitialParameterization\nD={(0.5, 0.5)}\n"
    )
    result = MarkdownGNNParser().parse_string(content)
    assert result.model is not None
    names = {p.name for p in result.model.parameters}
    assert {"A", "D"} <= names
    assert any("appears 2 times" in w for w in result.warnings)


def test_multimodel_file_parser_reports_first_model_only() -> None:
    content = _MODEL.format(name="First") + "\n---\n\n" + _MODEL.format(name="Second")
    result = MarkdownGNNParser().parse_string(content)
    assert result.model is not None
    assert result.model.model_name == "First"
    assert any("2 models" in w and "model 1 only" in w for w in result.warnings)


def test_multimodel_file_validate_checks_each_model() -> None:
    content = _MODEL.format(name="First") + "\n---\n\n" + _MODEL.format(name="Second")
    outcome = run_validation_checks(content, "m.md")
    assert not any(e.code == "GNN-E004" for e in outcome.errors), outcome.errors
    assert len(outcome.variables) == 6
    assert len(outcome.semantic["models"]) == 2


def test_multimodel_reexports_the_parser_splitter() -> None:
    assert multimodel_split is split_models
