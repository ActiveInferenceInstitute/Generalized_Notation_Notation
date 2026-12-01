"""One reading of GNN matrix literals across the parsers.

``gnn.schemas.matrix_literal.parse_matrix_literal`` is the value parser behind
the Markdown parser, ``gnn.extract`` and the ``gnn.schema`` dimension check.
The Markdown parser used to read ``{(a, b)}`` as the row ``[[a, b]]`` while the
extractor read a vector; both now read the literal against its declaration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from gnn.extract.pomdp_extractor import POMDPExtractor
from gnn.parsers import MarkdownGNNParser
from gnn.schema import parse_state_space, validate_matrix_dimensions
from gnn.schemas.matrix_literal import (
    MatrixLiteralError,
    conform_to_declaration,
    declared_shape_agrees,
    literal_shape,
    numeric_declared_shape,
    parse_matrix_literal,
)
from gnn.utils.runtime_safety.safe_eval import MATRIX_MAX_LEN

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("text", "declared", "expected"),
    [
        ("{(0.9, 0.1)}", None, [0.9, 0.1]),
        ("{(0.9, 0.1)}", (2,), [0.9, 0.1]),
        ("{(0.9, 0.1)}", (1, 2), [[0.9, 0.1]]),
        ("{(0.9, 0.1),}", None, [[0.9, 0.1]]),
        ("{(0.9, 0.1),}", (2,), [0.9, 0.1]),
        ("{(0.9, 0.1),}", (1, 2), [[0.9, 0.1]]),
        ("{0.9, 0.1}", None, [0.9, 0.1]),
        ("{0.5}", None, [0.5]),
        ("{(1.0)}", (1,), [1.0]),
        ("{(1.0)}", (1, 1), [[1.0]]),
        ("{((1.0))}", (1, 1), [[1.0]]),
        ("{(0.2, 0.3, 0.5)}", (3, 1), [0.2, 0.3, 0.5]),
        ("{(0.2, 0.3, 0.5),}", (3, 1), [0.2, 0.3, 0.5]),
        ("{(0.2), (0.8)}", (2, 1), [[0.2], [0.8]]),
        ("{((1, 0), (0, 1))}", (2, 2), [[1, 0], [0, 1]]),
        ("{((1, 0), (0, 1))}", (2, 2, 1), [[1, 0], [0, 1]]),
        ("{(1, 0), (0, 1)}", None, [[1, 0], [0, 1]]),
        ("{[[0.9, 0.1], [0.1, 0.9]]}", None, [[0.9, 0.1], [0.1, 0.9]]),
        ("{{0.8, 0.1}, {0.2, 0.9}}", (2, 2), [[0.8, 0.1], [0.2, 0.9]]),
        ("{(1, 2, 3); (4, 5, 6)}", None, [[1, 2, 3], [4, 5, 6]]),
        (
            "{\n  (0.9, 0.1),  # first row\n  (0.2, 0.8)   # second\n}",
            None,
            [[0.9, 0.1], [0.2, 0.8]],
        ),
        ("{}", (2,), []),
        ("[[1, 0]]", None, [[1, 0]]),
        ("0.5", (1,), 0.5),
    ],
)
def test_literal_grammar(
    text: str, declared: tuple[int, ...] | None, expected: Any
) -> None:
    value = parse_matrix_literal(text, declared)
    assert value == expected
    assert repr(value) == repr(expected)


def test_three_dimensional_tensor_keeps_every_axis() -> None:
    text = "{\n ((0.9, 0.1), (0.1, 0.9)),\n ((0.5, 0.5), (0.5, 0.5))\n}"
    value = parse_matrix_literal(text, (2, 2, 2))
    assert literal_shape(value) == (2, 2, 2)
    assert value[1] == [[0.5, 0.5], [0.5, 0.5]]


@pytest.mark.parametrize(
    "text",
    ["", "{(a, b)}", '{"x": 1}', "{(True, False)}", '{("a",)}', "{(0.1, ..., 0.1)}"],
)
def test_non_numeric_text_is_refused(text: str) -> None:
    with pytest.raises(MatrixLiteralError):
        parse_matrix_literal(text)


def test_bounded_evaluation_guards_apply() -> None:
    too_deep = "{" + "(" * 12 + "1" + ")" * 12 + "}"
    with pytest.raises(MatrixLiteralError, match="nesting depth"):
        parse_matrix_literal(too_deep)
    too_long = "{" + "0," * (MATRIX_MAX_LEN // 2 + 1) + "}"
    with pytest.raises(MatrixLiteralError, match="characters"):
        parse_matrix_literal(too_long)


def test_contradicting_values_are_returned_as_written() -> None:
    value = [[0.1, 0.2, 0.7]]
    assert conform_to_declaration(value, (4,)) is value
    assert not declared_shape_agrees(literal_shape(value), (4,))


@pytest.mark.parametrize(
    ("shape", "declared", "agrees"),
    [
        ((3,), (3,), True),
        ((3,), (3, 1), True),
        ((1, 3), (3, 1), False),
        ((3,), (1, 3), False),
        ((), (1,), True),
        ((), (1, 1), True),
        ((), (2,), False),
        ((3, 2, 2), (2, 2, 3), True),
        ((2, 2), (2, 2, 1), True),
        (None, (2, 2), False),
    ],
)
def test_declared_shape_agreement(
    shape: tuple[int, ...] | None, declared: tuple[int, ...], agrees: bool
) -> None:
    assert declared_shape_agrees(shape, declared) is agrees


def test_numeric_declared_shape_skips_symbolic_dimensions() -> None:
    assert numeric_declared_shape(["3", "1"]) == (3, 1)
    assert numeric_declared_shape([2, 2]) == (2, 2)
    assert numeric_declared_shape(["n", "2"]) is None
    assert numeric_declared_shape([]) is None


MODEL = """## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Literal Agreement

## StateSpaceBlock
A[2,2,type=float]
B[2,2,1,type=float]
C[1,2,type=float]
D[2,type=float]
E[2,1,type=float]
s[2,1,type=float]
o[2,1,type=int]

## Connections
D>s
s-A
A-o

## InitialParameterization
A={ ( (0.9, 0.1), (0.1, 0.9) ) }
B={ ( (1.0, 0.0), (0.0, 1.0) ) }
C={(0.0, 1.0)}
D={(0.5, 0.5)}
E={(0.3, 0.7),  # a row spelling of a column vector
}
F = {(0.25, 0.75)}

## Time
Static

## Footer
Literal Agreement
"""

EXPECTED = {
    "A": [[0.9, 0.1], [0.1, 0.9]],
    "B": [[1.0, 0.0], [0.0, 1.0]],
    "C": [[0.0, 1.0]],
    "D": [0.5, 0.5],
    "E": [0.3, 0.7],
    "F": [0.25, 0.75],
}


def _markdown_values(content: str) -> dict[str, Any]:
    result = MarkdownGNNParser().parse_string(content)
    assert result.success, result.errors
    return {
        parameter.name: parameter.value
        for parameter in result.model.parameters
        if parameter.section == "InitialParameterization"
    }


def _extractor_values(content: str) -> dict[str, Any]:
    extractor = POMDPExtractor(strict_validation=False)
    sections = extractor._parse_sections(content)
    return extractor._parse_initial_parameterization(
        sections.get("InitialParameterization", ""),
        extractor._declared_parameter_shapes(sections.get("StateSpaceBlock", "")),
    )


def test_markdown_parser_and_extractor_read_the_same_values() -> None:
    assert _markdown_values(MODEL) == EXPECTED
    assert _extractor_values(MODEL) == EXPECTED


def test_schema_dimension_check_reads_the_same_values() -> None:
    variables, errors = parse_state_space(MODEL)
    assert errors == []
    codes = [e.code for e in validate_matrix_dimensions(MODEL, variables)]
    assert codes == ["GNN-W003"]  # F is undeclared
    contradiction = MODEL.replace("D[2,type=float]", "D[3,type=float]")
    variables, _ = parse_state_space(contradiction)
    errors = validate_matrix_dimensions(contradiction, variables)
    messages = [e.message for e in errors if e.code == "GNN-E002"]
    assert messages == ["Matrix 'D': declared shape 3 but parameterization has shape 2"]


def _runnable_models() -> list[Path]:
    return sorted(
        path
        for path in (REPO / "input" / "gnn_files").rglob("*.md")
        if "## InitialParameterization" in path.read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    "path", _runnable_models(), ids=lambda path: path.relative_to(REPO).as_posix()
)
def test_runnable_models_read_identically(path: Path) -> None:
    """Every numeric value of the exemplar corpus has one reading."""
    content = path.read_text(encoding="utf-8")
    markdown = _markdown_values(content)
    extracted = _extractor_values(content)
    numeric = {
        name: value
        for name, value in markdown.items()
        if isinstance(value, list) and literal_shape(value) is not None
    }
    assert numeric, "the corpus model declares no numeric parameters"
    for name, value in numeric.items():
        assert extracted.get(name) == value, name
