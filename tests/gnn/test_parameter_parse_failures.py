"""Unparseable or multi-line parameter literals are not silently skipped (core-025)."""

from __future__ import annotations

from gnn.parsers.markdown_parser import MarkdownGNNParser
from gnn.schema.parameter_dimensions import validate_matrix_dimensions
from gnn.schema.parser import parse_state_space


def _model(params: str) -> str:
    return (
        "## ModelName\nParams\n\n"
        "## StateSpaceBlock\nA[2,2,type=float]\nD[2,type=float]\n\n"
        "## Connections\nD>A\n\n"
        f"## InitialParameterization\n{params}\n"
    )


def _errors(content: str) -> list[str]:
    variables, _ = parse_state_space(content)
    return [
        f"{e.code} {e.message}" for e in validate_matrix_dimensions(content, variables)
    ]


def test_unparseable_declared_literal_is_e002() -> None:
    errors = _errors(_model("A={(0.5, 0.5), (0.5 0.5)}\nD={(0.5, 0.5)}"))
    assert any(
        e.startswith("GNN-E002") and "'A'" in e and "could not be parsed" in e
        for e in errors
    ), errors


def test_literal_on_following_lines_is_shape_checked() -> None:
    content = _model("A=\n{\n  (0.5, 0.5, 0.0),\n  (0.5, 0.5, 1.0)\n}\nD={(0.5, 0.5)}")
    errors = _errors(content)
    assert any(
        e.startswith("GNN-E002") and "'A'" in e and "2x3" in e for e in errors
    ), errors


def test_literal_on_following_lines_with_matching_shape_passes() -> None:
    content = _model("A=\n{\n  (0.5, 0.5),\n  (0.5, 0.5)\n}\nD={(0.5, 0.5)}")
    assert _errors(content) == []


def test_empty_assignment_before_next_one_is_reported() -> None:
    errors = _errors(_model("A=\nD={(0.5, 0.5)}"))
    assert any(e.startswith("GNN-E002") and "'A'" in e for e in errors), errors
    assert not any("'D'" in e for e in errors), errors


def test_markdown_parser_does_not_split_a_missing_comma_into_text() -> None:
    result = MarkdownGNNParser().parse_string(_model("A={(0.5, 0.5), (0.5 0.5)}"))
    assert result.model is not None
    value = {p.name: p.value for p in result.model.parameters}["A"]
    assert value != [[0.5, 0.5], ["0.5 0.5"]]
    assert not isinstance(value, list)


def test_quoted_strings_with_spaces_still_parse() -> None:
    result = MarkdownGNNParser().parse_string(
        _model('labels={("left door", "right door")}')
    )
    assert result.model is not None
    value = {p.name: p.value for p in result.model.parameters}["labels"]
    assert value == [["left door", "right door"]]
