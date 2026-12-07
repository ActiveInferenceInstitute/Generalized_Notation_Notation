"""An undeclared symbolic dimension is an error, and its message says so (core-101)."""

from __future__ import annotations

from gnn.type_checker import GNNTypeChecker

_MODEL = """## GNNSection
ActInfPOMDP

## ModelName
UndeclaredDim

## StateSpaceBlock
s[3,1,type=float]
G[π,type=float]

## Connections
s-G

## Footer
UndeclaredDim
"""


def test_undeclared_symbolic_dimension_fails_with_actionable_error() -> None:
    result = GNNTypeChecker().validate_content(_MODEL, source_name="m.gnn")
    assert result["valid"] is False
    messages = [e for e in result["errors"] if "unresolved dimension 'π'" in e]
    assert messages, result["errors"]
    message = messages[0]
    assert "no variable named 'π' is declared" in message
    assert "π[3]" in message
    assert "using 1 for estimation" not in message


def test_declaring_the_symbol_resolves_the_dimension() -> None:
    declared = _MODEL.replace("G[π,type=float]", "π[3,type=float]\nG[π,type=float]")
    result = GNNTypeChecker().validate_content(declared, source_name="m.gnn")
    assert not any("unresolved dimension" in e for e in result["errors"])
