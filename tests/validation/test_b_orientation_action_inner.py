"""Action-innermost B literals: Step 5 and Step 6 read them as declared.

A ``B[S,S,A]`` literal with ``S != A`` is nested ``values[x][y][a]``. Its
outer elements are ``S x A`` matrices, which cannot be per-action
transition slices; reading them as such made row-stochastic data look
canonical (core-012). The transposition of such a literal must keep the
canonical ``(next, prev, action)`` nesting (core-013).
"""

from __future__ import annotations

from typing import Any

from gnn.type_checker import GNNTypeChecker
from gnn.type_checker.checking.dimensions import _b_orientation_verdict
from gnn.validation.orientation import scan_b_orientation, transpose_b_to_canonical

# Per-action slices M_a[prev][next], row-stochastic only (textbook layout).
_M0 = [[0.8, 0.2, 0.0], [0.1, 0.7, 0.2], [0.5, 0.5, 0.0]]
_M1 = [[0.6, 0.4, 0.0], [0.3, 0.3, 0.4], [0.9, 0.0, 0.1]]
# Stored (prev, next, action): stored[p][n][a] = M_a[p][n].
_ROW_STORED = [[[_M0[p][n], _M1[p][n]] for n in range(3)] for p in range(3)]
# Canonical (next, prev, action): canonical[n][p][a] = M_a[p][n].
_CANONICAL = [[[_M0[p][n], _M1[p][n]] for p in range(3)] for n in range(3)]


def _literal(values: list[Any]) -> str:
    def fmt(node: Any) -> str:
        if isinstance(node, list):
            return "(" + ", ".join(fmt(item) for item in node) + ")"
        return repr(float(node))

    return "B={\n" + ",\n".join("  " + fmt(block) for block in values) + "\n}"


def _model(values: list[Any]) -> str:
    return (
        "## GNNSection\nActInfPOMDP\n\n"
        "## ModelName\nActionInner\n\n"
        "## StateSpaceBlock\n"
        "B[3,3,2,type=float]  # B[next_state, previous_state, action]\n"
        "s[3,1,type=float]\n\n"
        "## InitialParameterization\n"
        f"{_literal(values)}\n\n"
        "## Connections\ns-s\n\n"
        "## Footer\nActionInner\n"
    )


def test_step6_flags_row_stochastic_action_inner_b() -> None:
    result = scan_b_orientation(_model(_ROW_STORED))
    tensor = result["tensors"][0]
    assert tensor["orientation"] == "row_stochastic"
    assert tensor["action_axis"] == "inner"
    assert tensor["flipped_slices"] == [0, 1]
    assert len(result["warnings"]) == 1


def test_step6_canonical_action_inner_b_stays_silent() -> None:
    result = scan_b_orientation(_model(_CANONICAL))
    tensor = result["tensors"][0]
    assert tensor["orientation"] == "canonical"
    assert tensor["action_axis"] == "inner"
    assert result["warnings"] == []


def test_step5_verdicts_read_action_innermost() -> None:
    assert _b_orientation_verdict(_ROW_STORED) == "row"
    assert _b_orientation_verdict(_CANONICAL) == "column"


def test_step5_strict_rejects_row_stochastic_action_inner_b() -> None:
    checker = GNNTypeChecker(strict_mode=True)
    bad = checker.validate_content(_model(_ROW_STORED), source_name="b.gnn")
    assert bad["valid"] is False
    assert any("[GNN-E002]" in e for e in bad["errors"])
    good = checker.validate_content(_model(_CANONICAL), source_name="b.gnn")
    assert not any("[GNN-E002]" in e for e in good["errors"])


def test_transpose_action_inner_keeps_canonical_nesting() -> None:
    transposed = transpose_b_to_canonical(_ROW_STORED, "inner")
    assert transposed == _CANONICAL
    assert (
        len(transposed) == 3 and len(transposed[0]) == 3 and len(transposed[0][0]) == 2
    )


def test_transpose_option_reverifies_action_inner_tensor() -> None:
    tensor = scan_b_orientation(_model(_ROW_STORED), transpose_b=True)["tensors"][0]
    assert tensor["transposed"] is True
    assert tensor["canonical_after_transpose"] is True
