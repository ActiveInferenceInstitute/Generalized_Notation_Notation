"""Schema connection parser accepts the spec's connection forms (core-024)."""

from __future__ import annotations

import pytest

from gnn.schema.parser import parse_connections


def _parse(lines: str) -> tuple[list[tuple[str, str, bool]], list[str]]:
    edges, errors = parse_connections(f"## Connections\n{lines}\n")
    return [(e.source, e.target, e.directed) for e in edges], [e.code for e in errors]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("D>s   # prior", [("D", "s", True)]),
        ("s > o", [("s", "o", True)]),
        ("s - A", [("s", "A", False)]),
        ("s->o", [("s", "o", True)]),
        ("s'>o:observes", [("s'", "o", True)]),
        ("s_t+1>o", [("s_t+1", "o", True)]),
        ("γ>π", [("γ", "π", True)]),
        (
            "(s_f0, u)>B_f0",
            [("s_f0", "B_f0", True), ("u", "B_f0", True)],
        ),
        (
            "(s, u) > (B, C)",
            [("s", "B", True), ("s", "C", True), ("u", "B", True), ("u", "C", True)],
        ),
    ],
)
def test_accepted_forms(line: str, expected: list[tuple[str, str, bool]]) -> None:
    edges, errors = _parse(line)
    assert errors == []
    assert edges == expected


def test_label_is_kept() -> None:
    edges, _ = parse_connections("## Connections\nA>B:likelihood\n")
    assert edges[0].label == "likelihood"


@pytest.mark.parametrize("line", ["A B", "A>>B", "(A, B", "3x>y", "A>"])
def test_invalid_lines_are_still_e005(line: str) -> None:
    edges, errors = _parse(line)
    assert edges == []
    assert errors == ["GNN-E005"]


def test_grouped_undeclared_name_warns_once() -> None:
    _, errors = parse_connections(
        "## Connections\n(s, x)>A\n", known_variables={"s", "A"}
    )
    assert [e.code for e in errors] == ["GNN-W002"]
    assert "'x'" in errors[0].message
