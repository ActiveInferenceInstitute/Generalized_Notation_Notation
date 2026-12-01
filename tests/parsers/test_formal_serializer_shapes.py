"""TLA+, Coq, Alloy and Z declarations follow each variable's declared shape.

These serializers typed every variable as a scalar (``A \\in Real``,
``Parameter A : R.``, ``sig A { value: Int }``, ``A: ℝ``). They remain
round-trip carriers without initial states or dynamics, but a declared vector
or matrix is now a function over its index ranges, a symbolic size is a
declared constant, and GNN's ``[1]`` scalar stays a scalar.
"""

from __future__ import annotations

import pytest

from gnn.parsers import GNNFormat, MarkdownGNNParser
from gnn.parsers.common import GNNInternalRepresentation
from gnn.parsers.system import PARSER_REGISTRY, SERIALIZER_REGISTRY

SOURCE = """## ModelName
Shaped Model

## StateSpaceBlock
A[3,2,type=float]
s[n_states,1,type=float]
o[3,type=categorical]
c[2,type=bool]
t[1,type=int]

## Connections
s>A
A>o
"""

EXPECTED: dict[GNNFormat, list[str]] = {
    GNNFormat.TLA_PLUS: [
        "CONSTANTS\n  n_states\n",
        "  /\\ A \\in [(1..3) \\X (1..2) -> Real]\n",
        "  /\\ c \\in [1..2 -> BOOLEAN]\n",
        "  /\\ o \\in [1..3 -> Nat]\n",
        "  /\\ s \\in [(1..n_states) \\X (1..1) -> Real]\n",
        "  /\\ t \\in Int\n",
    ],
    GNNFormat.COQ: [
        "Parameter n_states : nat.\n",
        "Parameter A : Fin.t 3 -> Fin.t 2 -> R.\n",
        "Parameter c : Fin.t 2 -> bool.\n",
        "Parameter o : Fin.t 3 -> nat.\n",
        "Parameter s : Fin.t n_states -> Fin.t 1 -> R.\n",
        "Parameter t : Z.\n",
    ],
    GNNFormat.ALLOY: [
        "one sig n_states {\n  value: one Int\n}\n",
        "one sig A {\n  value: Int -> Int -> lone Int\n}\n",
        "  all i0, i1: Int | some A.value[i0][i1] implies"
        " (i0 >= 0 and i0 < 3 and i1 >= 0 and i1 < 2)\n",
        "  all i0, i1: Int | some s.value[i0][i1] implies"
        " (i0 >= 0 and i0 < n_states.value and i1 >= 0 and i1 < 1)\n",
        "one sig t {\n  value: one Int\n}\n",
    ],
    GNNFormat.Z_NOTATION: [
        "│ n_states: ℕ\n",
        "│ A: (1 .. 3) × (1 .. 2) → ℝ\n",
        "│ c: (1 .. 2) → 𝔹\n",
        "│ s: ℤ × ℤ ⇸ ℝ\n",
        "│ t: ℤ\n",
        "│ dom s = (1 .. n_states) × (1 .. 1)\n",
        "┌─ ShapedModelState ─┐\n│ ShapedModel\n└",
    ],
}

#: Scalar typings the serializers used to emit for every variable.
SCALAR_ARRAYS: dict[GNNFormat, list[str]] = {
    GNNFormat.TLA_PLUS: ["A \\in Real", "s \\in Real", "Seq(Nat)"],
    GNNFormat.COQ: ["Parameter A : R.", "Parameter o : list nat."],
    GNNFormat.ALLOY: ["  value: Int,", "dimensions: seq Int"],
    GNNFormat.Z_NOTATION: ["│ A: ℝ", "│ s: ℕ", "∈ ℕ"],
}


@pytest.fixture(scope="module")
def model() -> GNNInternalRepresentation:
    parsed = MarkdownGNNParser().parse_string(SOURCE)
    assert parsed.success, parsed.errors
    return parsed.model


@pytest.mark.parametrize("fmt", list(EXPECTED), ids=lambda fmt: fmt.value)
def test_declarations_follow_declared_shapes(
    model: GNNInternalRepresentation, fmt: GNNFormat
) -> None:
    text = SERIALIZER_REGISTRY[fmt]().serialize(model)
    for fragment in EXPECTED[fmt]:
        assert fragment in text, fragment
    for fragment in SCALAR_ARRAYS[fmt]:
        assert fragment not in text, fragment


@pytest.mark.parametrize("fmt", list(EXPECTED), ids=lambda fmt: fmt.value)
def test_shapes_survive_the_round_trip(
    model: GNNInternalRepresentation, fmt: GNNFormat
) -> None:
    text = SERIALIZER_REGISTRY[fmt]().serialize(model)
    restored = PARSER_REGISTRY[fmt]().parse_string(text)
    assert restored.success, restored.errors
    shapes = {v.name: (v.dimensions, v.constraints) for v in restored.model.variables}
    assert shapes == {v.name: (v.dimensions, v.constraints) for v in model.variables}
