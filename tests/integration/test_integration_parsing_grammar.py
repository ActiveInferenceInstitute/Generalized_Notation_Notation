"""core-042: integration/schema_validator parsers read lines with the shared grammar."""

from __future__ import annotations

from gnn.integration.parsing import parse_connections, parse_state_components
from gnn.schema_validator.syntax import GNNParser

CONTENT = """## StateSpaceBlock
s_t[3,type=float]
s_t+1[3,type=float]
s'[2]   # primed state
u_t[2]

## Connections
(s_t,u_t)>B_t   # grouped
B_t>s_t+1
s_t-o:likelihood
a<b
"""


def test_integration_connections_expand_groups_and_keep_full_names() -> None:
    assert parse_connections(CONTENT) == [
        ("s_t", ">", "B_t"),
        ("u_t", ">", "B_t"),
        ("B_t", ">", "s_t+1"),
        ("s_t", "-", "o"),
        ("a", "<", "b"),  # outside the grammar: legacy regex keeps it
    ]


def test_integration_components_include_plus_and_primed_names() -> None:
    assert parse_state_components(CONTENT) == ["s_t", "s_t+1", "s'", "u_t"]


def test_schema_validator_reads_primed_variables_and_groups() -> None:
    parsed = GNNParser().parse_content(CONTENT)
    assert parsed.variables["s'"].dimensions == [2]
    assert parsed.variables["s'"].description == "primed state"
    first = parsed.connections[0]
    assert first.source == ["s_t", "u_t"] and first.target == "B_t"
    assert first.description == "grouped"
    labelled = parsed.connections[2]
    assert labelled.symbol == "-" and labelled.metadata == {"label": "likelihood"}
