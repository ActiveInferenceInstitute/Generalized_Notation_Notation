"""Markdown serialization keeps the tensor literal spelling the extractor reads.

``{(a,b)}`` is a vector and ``{(a,b),}`` a 1xN matrix. The Markdown parser
records the trailing comma and the serializer writes it back, so parse →
serialize → extract keeps shapes. A declared vector parses to a vector and is
written as ``{a,b}``, which every reader also reads as a vector.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn.extract.pomdp_extractor import extract_pomdp_from_file
from gnn.parsers import MarkdownGNNParser, MarkdownSerializer

TEMPLATE = """## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Literal Shapes

## StateSpaceBlock
A[1,2,type=float]
D[2,type=float]
s[2,1,type=float]
o[1,1,type=int]

## Connections
D>s
s-A
A-o

## InitialParameterization
{parameters}

## Time
Static

## Footer
Literal Shapes
"""


def _parameter(model: object, name: str) -> object:
    return next(p for p in model.parameters if p.name == name)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        ("A={(0.5,0.5),}", [[0.5, 0.5]]),
        ("A={\n  (0.5,0.5),\n}", [[0.5, 0.5]]),
        ("A={(0.5,0.5), # one row\n}", [[0.5, 0.5]]),
    ],
)
def test_single_row_matrix_survives_serialization(
    tmp_path: Path, literal: str, expected: list[list[float]]
) -> None:
    source = TEMPLATE.format(parameters=literal + "\nD={(0.5,0.5)}")
    parsed = MarkdownGNNParser().parse_string(source)
    assert parsed.success, parsed.errors
    a_param = _parameter(parsed.model, "A")
    assert a_param.metadata.get("markdown_trailing_comma") is True  # type: ignore[attr-defined]
    assert "markdown_trailing_comma" not in _parameter(parsed.model, "D").metadata  # type: ignore[attr-defined]

    written = MarkdownSerializer().serialize(parsed.model)
    assert "A={(0.5,0.5),}" in written
    assert "D={0.5,0.5}" in written

    path = tmp_path / "written.md"
    path.write_text(written, encoding="utf-8")
    state, _ = extract_pomdp_from_file(
        path, strict_validation=False, on_error="collect"
    )
    assert state is not None
    assert state.initial_parameterization["A"] == expected
    assert state.initial_parameterization["D"] == [0.5, 0.5]


def test_extractor_returns_lists_for_trailing_comma_literals(tmp_path: Path) -> None:
    path = tmp_path / "source.md"
    path.write_text(TEMPLATE.format(parameters="A={(1.0,),}"), encoding="utf-8")
    state, _ = extract_pomdp_from_file(
        path, strict_validation=False, on_error="collect"
    )
    assert state is not None
    value = state.initial_parameterization["A"]
    assert value == [[1.0]]
    assert type(value) is list and type(value[0]) is list
