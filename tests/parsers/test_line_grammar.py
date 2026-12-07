"""core-041: the shared GNN line grammar and its two consumers."""

from __future__ import annotations

import pytest

from gnn.parsers.line_grammar import (
    ConnectionLine,
    parse_assignment_head,
    parse_connection_line,
    parse_variable_head,
    split_inline_comment,
    strip_line_comment,
)
from gnn.parsers.markdown_parser import MarkdownGNNParser
from gnn.schema.parser import parse_connections, parse_state_space


@pytest.mark.parametrize(
    "line, expected",
    [
        ("D>s", ConnectionLine(("D",), ("s",), ">")),
        ("s-A", ConnectionLine(("s",), ("A",), "-")),
        ("s -> o", ConnectionLine(("s",), ("o",), "->")),
        ("s→o", ConnectionLine(("s",), ("o",), "→")),
        ("s-A:likelihood", ConnectionLine(("s",), ("A",), "-", "likelihood")),
        ("(s, π)>s'", ConnectionLine(("s", "π"), ("s'",), ">")),
        ("s_t+1>o", ConnectionLine(("s_t+1",), ("o",), ">")),
    ],
)
def test_connection_lines(line: str, expected: ConnectionLine) -> None:
    assert parse_connection_line(line) == expected


@pytest.mark.parametrize("line", ["", "s", "s<->o", "s|o", "1a>b", "s>o>x"])
def test_lines_outside_the_grammar(line: str) -> None:
    assert parse_connection_line(line) is None


def test_group_expands_to_every_pair() -> None:
    parsed = parse_connection_line("(a,b)>(c,d)")
    assert parsed is not None and parsed.directed
    assert parsed.edges() == [("a", "c"), ("a", "d"), ("b", "c"), ("b", "d")]
    assert not parse_connection_line("a-b").directed  # type: ignore[union-attr]


def test_variable_and_assignment_heads() -> None:
    assert parse_variable_head("γ[1,type=float]") == ("γ", "1,type=float")
    assert parse_variable_head("s'[3]") == ("s'", "3")
    assert parse_variable_head("3s[3]") is None
    assert parse_assignment_head("A = {(1, 0)}") == ("A", "{(1, 0)}")
    assert parse_assignment_head("s_t+1=3") is None  # '+' is not a parameter name


def test_comment_rules() -> None:
    assert strip_line_comment("s>o  # obs") == "s>o"
    assert strip_line_comment("{(0.9, 0.1), # row") == "{(0.9, 0.1),"
    assert split_inline_comment('{(0.5, "#x")} # note') == ('{(0.5, "#x")}', "note")
    assert split_inline_comment("[1, 2]") == ("[1, 2]", None)


def test_both_parsers_agree_on_grammatical_lines() -> None:
    content = (
        "## StateSpaceBlock\ns[2,type=float]\nπ[2]\ns'[2]\n\n"
        "## Connections\n(s, π)>s':transition # comment\ns-π\n"
    )
    variables, errors = parse_state_space(content)
    edges, conn_errors = parse_connections(
        content, known_variables={v.name for v in variables}
    )
    assert not errors and not conn_errors
    model = MarkdownGNNParser().parse_string("## ModelName\nM\n\n" + content).model
    assert [v.name for v in model.variables] == [v.name for v in variables]
    markdown_edges = [
        (source, target)
        for connection in model.connections
        for source in connection.source_variables
        for target in connection.target_variables
    ]
    assert markdown_edges == [(e.source, e.target) for e in edges]
    assert model.connections[0].annotation == "transition"
