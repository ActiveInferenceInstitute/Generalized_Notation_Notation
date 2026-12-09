"""Symbolic parameterizations warn instead of failing the shape check (core-102)."""

from __future__ import annotations

import pytest

from gnn.schema.parameter_dimensions import validate_matrix_dimensions
from gnn.schema.parser import parse_state_space


def _model(declaration: str, assignment: str) -> str:
    """Minimal model whose parameterization line is line 12."""
    return (
        "## ModelName\nSymbolic\n\n"
        "## StateSpaceBlock\n"
        "D[2,type=float]\n"
        f"{declaration}\n\n"
        "## Connections\nD>A\n\n"
        "## InitialParameterization\n"
        f"{assignment}\n"
    )


def _diagnostics(content: str) -> list[object]:
    variables, parse_errors = parse_state_space(content, file_path="model.md")
    assert not parse_errors
    return validate_matrix_dimensions(content, variables, file_path="model.md")


@pytest.mark.parametrize(
    ("declaration", "assignment", "variable"),
    [
        ("A[3,3,type=float]", "A=Identity[30]", "A"),
        ("B_transition[3,3,3,type=float]", "B_transition=identity(3)", "B_transition"),
        (
            "A[3,3,type=float]",
            "A=Learned(generator=g, artifact=a)",
            "A",
        ),
        ("A[3,3,type=float]", "A=RecognitionMatrix", "A"),
    ],
)
def test_symbolic_parameterization_warns_and_is_not_an_error(
    declaration: str, assignment: str, variable: str
) -> None:
    errors = _diagnostics(_model(declaration, assignment))
    assert [error.code for error in errors] == ["GNN-W005"]
    warning = errors[0]
    assert warning.severity == "warning"
    assert warning.file == "model.md"
    assert warning.line == 12
    assert warning.message == (
        f"Parameterization of '{variable}' is not a literal; shape not checked"
    )


def test_malformed_literal_is_still_e002() -> None:
    errors = _diagnostics(_model("A[3,3,type=float]", "A={(0.5 0.5)"))
    assert [error.code for error in errors] == ["GNN-E002"]
    assert "could not be parsed" in errors[0].message
    assert "'A'" in errors[0].message
