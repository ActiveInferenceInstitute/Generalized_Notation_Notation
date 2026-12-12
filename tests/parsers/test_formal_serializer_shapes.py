"""Shape declarations and embedded data are separate carrier contracts.

Check visible declarations independently of MODEL_DATA, then check the
registered reader on the complete output. No target-language tool is run.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from gnn.parsers import GNNFormat, MarkdownGNNParser
from gnn.parsers.common import GNNInternalRepresentation, Parameter
from gnn.parsers.system import PARSER_REGISTRY, SERIALIZER_REGISTRY
from gnn.parsers.unified_parser import UnifiedGNNParser, detect_gnn_format_from_content

SOURCE = """## ModelName
Shaped Model

## StateSpaceBlock
A[3,2,type=float]
s[n_states,1,type=float]
o[3,type=categorical]
c[2,type=bool]
t[1,type=int]
B[2,n_states,3,type=complex,unit=m]
flag[1,type=bool]
index[1,type=categorical]

## Connections
s>A
A>o
"""

EXPECTED: dict[GNNFormat, list[str]] = {
    GNNFormat.TLA_PLUS: [
        "  /\\ B \\in [(1..2) \\X (1..n_states) \\X (1..3) -> Real \\X Real]\n",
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
        "Parameter B : Fin.t 2 -> Fin.t n_states -> Fin.t 3 -> (R * R).\n",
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
        "one sig B {\n  value: Int -> Int -> Int -> lone univ\n}\n",
        "one sig t {\n  value: one Int\n}\n",
    ],
    GNNFormat.Z_NOTATION: [
        "│ n_states: ℕ\n",
        "│ A: (1 .. 3) × (1 .. 2) → ℝ\n",
        "│ c: (1 .. 2) → 𝔹\n",
        "│ s: ℤ × ℤ ⇸ ℝ\n",
        "│ t: ℤ\n",
        "│ dom B = (1 .. 2) × (1 .. n_states) × (1 .. 3)\n",
        "│ dom s = (1 .. n_states) × (1 .. 1)\n",
        "┌─ ShapedModelState ─┐\n│ ShapedModel\n└─────────────────┘",
    ],
    GNNFormat.ISABELLE: [
        'consts n_states :: "nat"',
        'type_synonym A = "(nat × nat) ⇀ real"',
        '"A_shape gnn_value ⟷ dom gnn_value = {..<3} × {..<2}"',
        'type_synonym B = "(nat × nat × nat) ⇀ complex"',
        '"B_shape gnn_value ⟷ dom gnn_value = {..<2} × {..<n_states} × {..<3}"',
        'type_synonym c = "nat ⇀ bool"',
        'type_synonym o = "nat ⇀ nat"',
        '"s_shape gnn_value ⟷ dom gnn_value = {..<n_states} × {..<1}"',
        'type_synonym t = "int"',
        'type_synonym flag = "bool"',
        'type_synonym index = "nat"',
    ],
    GNNFormat.AGDA: [
        "postulate n_states : ℕ",
        "postulate A : Fin 3 → Fin 2 → ℝ",
        "postulate B : Fin 2 → Fin n_states → Fin 3 → (ℝ × ℝ)",
        "postulate c : Fin 2 → Bool",
        "postulate o : Fin 3 → ℕ",
        "postulate s : Fin n_states → Fin 1 → ℝ",
        "postulate t : ℤ",
        "postulate flag : Bool",
        "postulate index : ℕ",
    ],
    GNNFormat.SCALA: [
        "  type n_states <: Int",
        "  type A = Fin[3] => Fin[2] => Double",
        "  type B = Fin[2] => Fin[n_states] => Fin[3] => (Double, Double)",
        "  type c = Fin[2] => Boolean",
        "  type o = Fin[3] => Int",
        "  type s = Fin[n_states] => Fin[1] => Double",
        "  type t = Int",
        "  type flag = Boolean",
        "  type index = Int",
    ],
    GNNFormat.HASKELL: [
        "type family N_states :: Nat",
        "data A = A (Finite 3 -> Finite 2 -> Double)",
        "data B = B (Finite 2 -> Finite N_states -> Finite 3 -> (Double, Double))",
        "data C = C (Finite 2 -> Bool)",
        "data O = O (Finite 3 -> Natural)",
        "data S = S (Finite N_states -> Finite 1 -> Double)",
        "data T = T Int",
        "data Flag = Flag Bool",
        "data Index = Index Natural",
    ],
    GNNFormat.MAXIMA: [
        "declare(n_states, integer);",
        'A: matrix_shape("float", [3, 2]);',
        'B: matrix_shape("complex", [2, n_states, 3]);',
        'c: matrix_shape("binary", [2]);',
        'o: matrix_shape("categorical", [3]);',
        's: matrix_shape("float", [n_states, 1]);',
        't: matrix_shape("integer", []);',
        'flag: matrix_shape("binary", []);',
        'index: matrix_shape("categorical", []);',
    ],
}

#: Scalar typings the serializers used to emit for every variable.
SCALAR_ARRAYS: dict[GNNFormat, list[str]] = {
    GNNFormat.TLA_PLUS: ["A \\in Real", "s \\in Real", "Seq(Nat)"],
    GNNFormat.COQ: ["Parameter A : R.", "Parameter o : list nat."],
    GNNFormat.ALLOY: ["  value: Int,", "dimensions: seq Int"],
    GNNFormat.Z_NOTATION: ["│ A: ℝ", "│ s: ℕ", "∈ ℕ"],
    GNNFormat.ISABELLE: ['type_synonym A = "real"', "nat list", "t_shape "],
    GNNFormat.AGDA: ["postulate A : ℝ", "List ℕ", "postulate t : Fin"],
    GNNFormat.SCALA: ["type A = Any", "List[Double]", " = identity"],
    GNNFormat.HASKELL: ["data A = A Double", " = undefined", "[Int]"],
    GNNFormat.MAXIMA: [": matrix[", "t: 0;"],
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
    declarations, marker, _ = text.partition("MODEL_DATA:")
    assert marker
    for fragment in EXPECTED[fmt]:
        assert fragment.rstrip() + "\n" in declarations, fragment
    for fragment in SCALAR_ARRAYS[fmt]:
        assert fragment not in declarations, fragment


@pytest.mark.parametrize("fmt", list(EXPECTED), ids=lambda fmt: fmt.value)
def test_shapes_survive_the_round_trip(
    model: GNNInternalRepresentation, fmt: GNNFormat
) -> None:
    text = SERIALIZER_REGISTRY[fmt]().serialize(model)
    restored = PARSER_REGISTRY[fmt]().parse_string(text)
    assert restored.success, restored.errors
    assert len(restored.model.variables) == len(model.variables)
    assert {
        v.name: (v.dimensions, v.data_type, v.constraints)
        for v in restored.model.variables
    } == {v.name: (v.dimensions, v.data_type, v.constraints) for v in model.variables}
    assert SERIALIZER_REGISTRY[fmt]().serialize(restored.model) == text


@pytest.mark.parametrize(
    "fmt, extent, declaration",
    [
        (GNNFormat.ISABELLE, 'consts n_2 :: "nat"', "dom gnn_value = {..<n_2}"),
        (GNNFormat.AGDA, "postulate n_2 : ℕ", "postulate x : Fin n_2 → ℝ"),
        (GNNFormat.SCALA, "  type n_2 <: Int", "  type x = Fin[n_2] => Double"),
        (
            GNNFormat.HASKELL,
            "type family N_2 :: Nat",
            "data X = X (Finite N_2 -> Double)",
        ),
        (
            GNNFormat.MAXIMA,
            "declare(n_2, integer);",
            'x: matrix_shape("continuous", [n_2]);',
        ),
    ],
)
def test_symbolic_vector_size_does_not_shadow_a_variable(
    fmt: GNNFormat,
    extent: str,
    declaration: str,
) -> None:
    parsed = MarkdownGNNParser().parse_string(
        "## ModelName\nShared\n\n## StateSpaceBlock\nn[1,type=int]\nx[n,type=continuous]\n"
    )
    assert parsed.success, parsed.errors
    text = SERIALIZER_REGISTRY[fmt]().serialize(parsed.model)
    declarations = text.partition("MODEL_DATA:")[0]
    assert extent in declarations
    assert declaration in declarations
    restored = PARSER_REGISTRY[fmt]().parse_string(text)
    assert restored.success, restored.errors
    assert {v.name: v.constraints for v in restored.model.variables} == {
        "n": {},
        "x": {"dimension_references": ["n"]},
    }


def test_maxima_parameter_cannot_overwrite_its_shape() -> None:
    parsed = MarkdownGNNParser().parse_string(SOURCE)
    assert parsed.success, parsed.errors
    value = "authored */ expression /*"
    parsed.model.parameters.append(Parameter(name="A", value=value))
    text = SERIALIZER_REGISTRY[GNNFormat.MAXIMA]().serialize(parsed.model)
    declarations = text.partition("MODEL_DATA:")[0]
    assert [line for line in declarations.splitlines() if line.startswith("A:")] == [
        'A: matrix_shape("float", [3, 2]);'
    ]
    assert "/* A = authored * / expression / * */" in declarations
    restored = PARSER_REGISTRY[GNNFormat.MAXIMA]().parse_string(text)
    assert restored.success, restored.errors
    assert [(p.name, p.value) for p in restored.model.parameters] == [("A", value)]


@pytest.mark.parametrize("fmt", list(EXPECTED), ids=lambda fmt: fmt.value)
def test_extensionless_export_selects_its_own_reader(
    tmp_path: Path, model: GNNInternalRepresentation, fmt: GNNFormat
) -> None:
    # A long annotation can push declarations past the 2,000-character
    # sniffing window. Its Markdown headings cannot change the carrier.
    annotated = replace(model, annotation="## ModelName\n" + "x" * 2100)
    path = tmp_path / "carrier"
    path.write_text(SERIALIZER_REGISTRY[fmt]().serialize(annotated), encoding="utf-8")
    restored = UnifiedGNNParser().parse_file(path)
    assert restored.success, restored.errors
    assert restored.model.source_format is fmt
    assert {v.name: v.constraints for v in restored.model.variables} == {
        v.name: v.constraints for v in model.variables
    }


@pytest.mark.parametrize("fmt", [GNNFormat.COQ, GNNFormat.Z_NOTATION, GNNFormat.MAXIMA])
def test_comment_end_at_sample_boundary(
    model: GNNInternalRepresentation, fmt: GNNFormat
) -> None:
    # Check every cut from inside the annotation through the first declaration.
    carrier = SERIALIZER_REGISTRY[fmt]()
    for n in range(1880, 2010):
        annotated = replace(model, annotation="## ModelName\n" + "x" * n)
        sample = carrier.serialize(annotated)[:2000]
        assert detect_gnn_format_from_content(sample) is fmt, n


@pytest.mark.parametrize(
    "text, fmt",
    [
        ("module Plain where\nimport Data.List\n", GNNFormat.HASKELL),
        ("module Plain where\nopen import Data.Nat\n", GNNFormat.AGDA),
        ('{"text": "{-# LANGUAGE DataKinds #-}"}', GNNFormat.JSON),
        (
            "## ModelName\nExample\n\n## ModelAnnotation\npackage gnn.categorical\n",
            GNNFormat.MARKDOWN,
        ),
    ],
)
def test_generated_headers_do_not_override_authored_content(
    text: str, fmt: GNNFormat
) -> None:
    assert detect_gnn_format_from_content(text) is fmt


@pytest.mark.parametrize(
    "preface",
    [
        "(* GNN Model: A *)",
        "(* GNN Model: A *)\n(* " + "x" * 2100 + " *)",
        "% Z Notation Specification for Probe\n% " + "x" * 2100,
        "/* GNN Maxima */\n/* GNN Model: A */\n/* " + "x" * 2100 + " */",
        "(* GNN Model: A *)\n(* any additional prose *)",
        "% Z Notation Specification for Probe\n% any additional prose",
        "/* GNN Maxima */",
        "/* GNN Maxima */\n/* GNN Model: A */",
        "package gnn.categorical",
        "% Z Notation Specification for Probe",
        "---- MODULE EXAMPLE ----",
    ],
    ids=lambda preface: preface[:35] + "-" + str(len(preface)),
)
def test_markdown_after_an_isolated_carrier_heading(
    tmp_path: Path, preface: str
) -> None:
    """Copied comments alone cannot override a Markdown model."""
    path = tmp_path / "model"
    text = preface + "\n\n## ModelName\nTest\n## StateSpaceBlock\nx[2,type=float]\n"
    path.write_text(text, encoding="utf-8")
    assert detect_gnn_format_from_content(text) is GNNFormat.MARKDOWN
    restored = UnifiedGNNParser().parse_file(path)
    assert restored.success, restored.errors
    assert restored.model.model_name == "Test"
    assert [v.name for v in restored.model.variables] == ["x"]
