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
    """Compare every initial assignment, including records and named options."""
    content = path.read_text(encoding="utf-8")
    markdown = _markdown_values(content)
    extracted = _extractor_values(content)
    schema = _schema_values(content)
    visualization = _visualization_values(content)
    assert markdown, "the corpus model declares no initial parameters"
    assert extracted == markdown
    assert schema == markdown
    assert visualization == markdown


def test_bare_option_is_text_and_never_a_matrix() -> None:
    source = MODEL.replace(
        "## InitialParameterization",
        "## InitialParameterization\nmode = mean_field  # named setting",
    )
    for reader in (
        _markdown_values,
        _extractor_values,
        _schema_values,
        _visualization_values,
    ):
        assert reader(source)["mode"] == "mean_field"
    from gnn.visualization.parse.markdown import parse_gnn_content

    assert "mode" not in parse_gnn_content(source)["matrices"]


@pytest.mark.parametrize(
    "text", ["true", "False", "null", "nan", "Inf", "x + y", "x()", "[x]", "x" * 10001]
)
def test_bare_option_does_not_accept_structures_or_special_values(text: str) -> None:
    from gnn.schemas.matrix_literal import bare_parameter_label

    assert bare_parameter_label(text) is None


def _schema_values(content: str) -> dict[str, Any]:
    from gnn.schema_validator.syntax import GNNParser

    return GNNParser(enhanced_validation=False).parse_content(content).parameters


def _visualization_values(content: str) -> dict[str, Any]:
    from gnn.visualization.parse.markdown import parse_gnn_content

    parsed = parse_gnn_content(content)
    assert "error" not in parsed
    return {p["name"]: p["value"] for p in parsed["parameters"]}


@pytest.mark.parametrize(
    "reader", [_markdown_values, _schema_values, _visualization_values]
)
def test_parameter_readers_follow_declared_dimensions_and_comments(reader: Any) -> None:
    assert reader(MODEL) == EXPECTED
    document = MODEL.replace(
        "A={ ( (0.9, 0.1), (0.1, 0.9) ) }",
        "A={\n  [9e-1, 0.1]; # } = 999\n  [0.1, 9e-1]\n} # 888",
    ).replace("F = {(0.25, 0.75)}", "F = {(0.25, 0.75),}")
    assert reader(document) == {**EXPECTED, "F": [[0.25, 0.75]]}


def test_visualization_never_samples_numbers_from_a_name_or_comment() -> None:
    from gnn.visualization.parse.markdown import parse_gnn_content

    parsed = parse_gnn_content(
        "## InitialParameterization\nA_7={(0.2,0.8), # 99\n(0.3,0.7)}"
    )
    assert len(parsed["matrices"]) == 1
    assert parsed["matrices"][0]["data"].tolist() == [0.2, 0.8, 0.3, 0.7]


@pytest.mark.parametrize(
    "reader", [_markdown_values, _schema_values, _visualization_values]
)
def test_corpus_readers_leave_symbolic_dimensions_and_conflicts_visible(
    reader: Any,
) -> None:
    document = """## StateSpaceBlock
row[1,2,type=float]
column[2,1,type=float]
unknown[n,2,type=float]
conflict[4,type=float]
## InitialParameterization
row=[0.3,0.7]
column={(0.3,0.7),}
unknown={(0.3,0.7)}
conflict={(0.3,0.7),}
## InitialParameterization
again={(0.2,0.8)}
"""
    assert reader(document) == {
        "row": [[0.3, 0.7]],
        "column": [0.3, 0.7],
        "unknown": [0.3, 0.7],
        "conflict": [[0.3, 0.7]],
        "again": [0.2, 0.8],
    }


def test_visualization_nonnumeric_values_cannot_create_numeric_samples() -> None:
    from gnn.visualization.parse.markdown import parse_gnn_content

    doc = (
        '## InitialParameterization\nlabels=["code2", "code7"]\nopts={"k": 3}\nblank={}'
    )
    assert _visualization_values(doc) == {
        "labels": ["code2", "code7"],
        "opts": {"k": 3},
        "blank": {},
    }
    assert parse_gnn_content(doc)["matrices"] == []


@pytest.mark.parametrize(
    "reader", [_markdown_values, _schema_values, _visualization_values]
)
def test_unit_attributes_comments_and_separators_preserve_axes(reader: Any) -> None:
    document = """## StateSpaceBlock
row[1,2,type=float,unit=m]
alt[1,2,type=float]
## InitialParameterization
row=[0.2, # first
0.8]
alt=[0.2;0.8]
A={(1,0), # note {
(0,1)} # {
B=1
labels={("go","stay"),("go","stay")}
"""
    assert reader(document) == {
        "row": [[0.2, 0.8]],
        "alt": [[0.2, 0.8]],
        "A": [[1, 0], [0, 1]],
        "B": 1,
        "labels": [["go", "stay"], ["go", "stay"]],
    }


def test_visualization_keeps_json_data_and_repeated_rows() -> None:
    document = (
        '## InitialParameterization\nflags=[true,false]\nmeta={"flags":[true,false]}'
    )
    assert _visualization_values(document) == {
        "flags": [True, False],
        "meta": {"flags": [True, False]},
    }
