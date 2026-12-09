"""core-053: the retired brace syntax is not parsed by the consistency checker."""

from __future__ import annotations

from gnn.validation.consistency_checker import ConsistencyChecker

BRACE_TEXT = (
    "StateSpaceBlock {\n  Name: s\n  Dimensions: 2\n}\n"
    "StateSpaceBlock {\n}\n"
    "Connection {\n  From: s\n}\n"
)


def test_brace_text_is_treated_as_having_no_gnn_sections() -> None:
    result = ConsistencyChecker().check(BRACE_TEXT)
    warnings = [str(warning) for warning in result.get("warnings", [])]
    assert not any("Empty StateSpaceBlock" in warning for warning in warnings)
    assert not any("Missing required fields" in warning for warning in warnings)
    assert not any("Unbalanced braces" in warning for warning in warnings)
    assert result == ConsistencyChecker().check("no GNN sections here\n")
