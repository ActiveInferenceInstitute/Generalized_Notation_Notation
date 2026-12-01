"""Bracketed list literals inside braces parse to their values, never to ``[]``.

``A={[[0.9, 0.1], [0.1, 0.9]]}`` used to parse to an empty list without a
warning, because the braced-matrix reader only understood parenthesised rows
and dropped every row it could not read. The Markdown parser now reads
bracket lists the way ``gnn.extract`` does, and a row it cannot read keeps
the parameter as text instead of vanishing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn.extract.pomdp_extractor import extract_pomdp_from_file
from gnn.parsers.markdown_parser import MarkdownGNNParser

TEMPLATE = """## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Bracket Literals

## StateSpaceBlock
A[2,2,type=float]
s[2,1,type=float]
o[2,1,type=int]

## Connections
s-A
A-o

## InitialParameterization
A={literal}

## Time
Static

## Footer
Bracket Literals
"""


def _markdown_value(text: str) -> object:
    parsed = MarkdownGNNParser().parse_string(text)
    assert parsed.success, parsed.errors
    return next(p.value for p in parsed.model.parameters if p.name == "A")


@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        ("{[[0.9, 0.1], [0.1, 0.9]]}", [[0.9, 0.1], [0.1, 0.9]]),
        ("{[0.9, 0.1], [0.1, 0.9]}", [[0.9, 0.1], [0.1, 0.9]]),
        (
            "{\n  # one matrix\n  [[0.9, 0.1],\n   [0.1, 0.9]]\n}",
            [[0.9, 0.1], [0.1, 0.9]],
        ),
        ("{[[0.9, 0.1]]}", [[0.9, 0.1]]),
        ("{[0.9, 0.1]}", [0.9, 0.1]),
        ("{[0.9, 0.1],}", [[0.9, 0.1]]),
    ],
)
def test_bracket_lists_match_the_extractor(
    tmp_path: Path, literal: str, expected: object
) -> None:
    text = TEMPLATE.replace("{literal}", literal)
    assert _markdown_value(text) == expected

    path = tmp_path / "model.md"
    path.write_text(text, encoding="utf-8")
    state, _ = extract_pomdp_from_file(
        path, strict_validation=False, on_error="collect"
    )
    assert state is not None
    assert state.initial_parameterization["A"] == expected


def test_parenthesised_rows_are_unchanged() -> None:
    text = TEMPLATE.replace("{literal}", "{(0.9, 0.1), (0.1, 0.9)}")
    assert _markdown_value(text) == [[0.9, 0.1], [0.1, 0.9]]


def test_an_unreadable_row_keeps_the_value_as_text() -> None:
    text = TEMPLATE.replace(
        "{literal}", "{\n  still: eye(2),\n  left: shift(eye(2))\n}"
    )
    value = _markdown_value(text)
    assert isinstance(value, str)
    assert "eye(2)" in value and "shift(eye(2))" in value
