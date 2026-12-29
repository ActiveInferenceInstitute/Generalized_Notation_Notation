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


@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        ("(label, 1e-3)", ("label", 0.001)),
        ("[label, [1e-3]]", ["label", [0.001]]),
        ("(label, [1E-3, (right, +2e2)])", ("label", [0.001, ("right", 200.0)])),
        ('[left, ["1e999", "a,b", 1e-3]]', ["left", ["1e999", "a,b", 0.001]]),
        ('["a, (b)", [right, -1e-2]]', ["a, (b)", ["right", -0.01]]),
        ("{(left, [1e-3, 2])}", [["left", [0.001, 2]]]),
        ("{{left,1e-3},{right,1}}", [["left", 0.001], ["right", 1]]),
        ("{(left, {right, 1e-3})}", [["left", ["right", 0.001]]]),
        ('{(left, {"rate": 1e-3})}', [["left", {"rate": 0.001}]]),
        ("{(left, 1e-3); (right, 1E1)}", [["left", 0.001], ["right", 10.0]]),
        ('{("left, door", (1e-3, right))}', [["left, door", [0.001, "right"]]]),
        ("[label, 1E-3, -2e+2, +4, true]", ["label", 0.001, -200.0, 4, True]),
        ("{(left, +2E3), (right, -.5e-1)}", [["left", 2000.0], ["right", -0.05]]),
        ('[label, "1e-3", energy, -1]', ["label", "1e-3", "energy", -1]),
    ],
)
def test_numeric_cells_in_mixed_literals(literal: str, expected: object) -> None:
    assert _markdown_value(TEMPLATE.replace("{literal}", literal)) == expected


def test_mixed_cells_keep_integer_precision_and_reject_nonfinite_numbers() -> None:
    parser = MarkdownGNNParser()
    values = parser._parse_parameter_value("[label, 9007199254740993, 1e0]")
    assert type(values[1]) is int and values[1] == 9007199254740993
    assert type(values[2]) is float and values[2] == 1.0
    for token in ("1e999", "NaN", "-inf"):
        with pytest.raises(ValueError, match="finite"):
            parser._parse_parameter_value(f"(label, {token})")


@pytest.mark.parametrize(
    "literal",
    [
        "(label, 1e999)",
        "[label, [1e999]]",
        "([left, (1, -1E999)], right)",
        "[label, [other, NaN]]",
        '[label, [true, "ok", 1e999]]',
        "{(left, [1e999])}",
        "[label, NaN]",
        "{(left, -inf), (right, 0.5)}",
        '("label", -1e999)',
        '["label", [1e999]]',
        '[true, "label", 1e999]',
        '{"policy": ("left", 1e999)}',
        "{(0.5, 1e999), (0.5, 0.5)}",
        "{{left,1e999},{right,1}}",
        "{(left, {right, 1e999})}",
    ],
)
def test_nonfinite_assignment_is_a_document_error(literal: str) -> None:
    """Every literal path must report the affected assignment to the caller."""
    text = TEMPLATE.replace("{literal}", literal)
    parsed = MarkdownGNNParser().parse_string(text)
    assert not parsed.success
    (message,) = parsed.errors
    assert "InitialParameterization" in message and "GNN-E006" in message
    assert "'A'" in message and "finite" in message
    assert all(parameter.name != "A" for parameter in parsed.model.parameters)
    assert literal in parsed.model.raw_sections["InitialParameterization"]


def test_quoted_nonfinite_spellings_are_still_labels() -> None:
    text = TEMPLATE.replace("{literal}", '["NaN", "-inf", "1e999", 1e-3]')
    assert _markdown_value(text) == ["NaN", "-inf", "1e999", 0.001]


def test_mixed_row_preserves_hash_and_trailing_comma() -> None:
    text = TEMPLATE.replace("{literal}", '{("left, #1", [1e-3, right]),}')
    parsed = MarkdownGNNParser().parse_string(text)
    assert parsed.success, parsed.errors
    parameter = next(p for p in parsed.model.parameters if p.name == "A")
    assert parameter.value == [["left, #1", [0.001, "right"]]]
    assert parameter.metadata["markdown_trailing_comma"] is True


def test_mixed_sequence_checks_the_whole_nesting_budget() -> None:
    """Only bounded subexpressions are eligible for recursive parsing."""
    nested = "[step, " * 9 + "1e-3" + "]" * 9
    value = _markdown_value(TEMPLATE.replace("{literal}", f"[label, {nested}]"))
    expected: object = 0.001
    for _ in range(9):
        expected = ["step", expected]
    assert value == ["label", expected]

    too_deep = f"[{nested}]"
    text = TEMPLATE.replace("{literal}", f"[label, {too_deep}]")
    parsed = MarkdownGNNParser().parse_string(text)
    assert not parsed.success
    (message,) = parsed.errors
    assert "GNN-E006" in message and "nesting depth 10" in message
    assert all(parameter.name != "A" for parameter in parsed.model.parameters)


@pytest.mark.parametrize(
    ("literal", "diagnostic"),
    [
        ("[label, (right, 1e-3]]", "mismatched"),
        ("[label, [1e-3]", "unterminated"),
        ("[label, [" + "1," * 5_000 + "2]]", "10000 characters"),
    ],
)
def test_invalid_mixed_sequence_is_a_document_error(
    literal: str, diagnostic: str
) -> None:
    parsed = MarkdownGNNParser().parse_string(TEMPLATE.replace("{literal}", literal))
    assert not parsed.success
    (message,) = parsed.errors
    assert "GNN-E006" in message and "'A'" in message and diagnostic in message
    assert all(parameter.name != "A" for parameter in parsed.model.parameters)
