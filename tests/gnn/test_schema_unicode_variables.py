"""Schema parser accepts Unicode variable names and reports bad declarations (core-023)."""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn.parsers.markdown_parser import MarkdownGNNParser
from gnn.schema.parameter_dimensions import validate_matrix_dimensions
from gnn.schema.parser import parse_state_space

ROOT = Path(__file__).resolve().parents[2]


def _model(ssb: str, params: str = "") -> str:
    return (
        "## ModelName\nGreek\n\n"
        f"## StateSpaceBlock\n{ssb}\n\n"
        "## Connections\ns>o\n\n"
        f"## InitialParameterization\n{params}\n"
    )


def test_greek_names_are_parsed() -> None:
    content = _model("s[2,1,type=float]\nω[1,type=float]\nγ[1,type=float]\nβ[1]")
    variables, errors = parse_state_space(content)
    assert [v.name for v in variables] == ["s", "ω", "γ", "β"]
    assert errors == []


def test_duplicate_greek_name_is_e004() -> None:
    variables, errors = parse_state_space(_model("γ[1,type=float]\nγ[2,type=float]"))
    assert [e.code for e in errors] == ["GNN-E004"]
    assert "γ" in errors[0].message


def test_greek_parameter_shape_mismatch_is_e002() -> None:
    content = _model("γ[2,type=float]", "γ={(1.0, 2.0, 3.0)}")
    variables, _ = parse_state_space(content)
    errors = validate_matrix_dimensions(content, variables)
    assert any(e.code == "GNN-E002" and "γ" in e.message for e in errors), errors


def test_unparseable_declaration_is_reported() -> None:
    _, errors = parse_state_space(_model("s[2,1,type=float]\n3bad[2]"))
    assert [e.code for e in errors] == ["GNN-E005"]
    assert "3bad[2]" in errors[0].message


@pytest.mark.parametrize(
    ("declaration", "key"),
    [
        ("q[1,type=int,type=float]", "type"),
        ("q[1,default=ones,default=zeros]", "default"),
    ],
)
def test_conflicting_variable_attributes_fail_both_readers(
    declaration: str, key: str
) -> None:
    content = _model(declaration)
    message = f"Conflicting values for variable attribute '{key}'"

    variables, errors = parse_state_space(content, file_path="model.gnn.md")
    assert variables == []
    assert [(error.code, error.line, error.file) for error in errors] == [
        ("GNN-E005", 5, "model.gnn.md")
    ]
    assert message in errors[0].message

    result = MarkdownGNNParser().parse_string(content)
    assert not result.success
    assert any(message in error for error in result.errors)


def test_matching_variable_attributes_keep_their_value() -> None:
    content = _model("q[1,type=float, type = float,default=ones,default=ones]")
    variables, errors = parse_state_space(content)
    assert errors == []
    assert [(variable.dtype, variable.default) for variable in variables] == [
        ("float", "ones")
    ]

    result = MarkdownGNNParser().parse_string(content)
    assert result.success, result.errors
    assert [
        (var.data_type.value, var.constraints) for var in result.model.variables
    ] == [("float", {"default": "ones"})]


@pytest.mark.parametrize(
    "relative",
    ["precision/precision_weighted.md", "precision/curiosity_driven_agent.md"],
)
def test_counts_agree_with_markdown_parser(relative: str) -> None:
    content = (ROOT / "input" / "gnn_files" / relative).read_text(encoding="utf-8")
    variables, errors = parse_state_space(content)
    result = MarkdownGNNParser().parse_string(content)
    assert result.model is not None
    assert len(variables) == len(result.model.variables)
    assert errors == []
