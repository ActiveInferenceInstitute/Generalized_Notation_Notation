"""Cascadia river homing: a real H3 spatial model through the strict exporter.

The fixtures under ``tests/export/cascadia/`` are byte copies of the
GEO-INFER-ACT Cascadia example (``GEO-INFER-ACT/examples/cascadia/data/`` in
the GEO_INFER checkout): the GNN v1 source GEO-INFER rendered from measured
NHDPlus HR lower Smith River geometry on H3 resolution 8, its state-ID order,
and the ``gnn-geo-infer/1`` artifact this exporter produced from them.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from gnn.export.geo_infer import build_geo_infer_artifact
from gnn.export.notation_metadata import derive_geo_metadata
from gnn.extract.pomdp_extractor import extract_pomdp_from_content

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "cascadia"
SOURCE = FIXTURES / "smith_river_homing.gnn.md"
STATE_IDS = FIXTURES / "smith_river_homing.state_ids.json"
GOLDEN = FIXTURES / "smith_river_homing.geo-infer.json"
STEP_SECONDS = 21600


def _export(text: str | None = None) -> dict:
    return build_geo_infer_artifact(
        SOURCE.read_text(encoding="utf-8") if text is None else text,
        step_seconds=STEP_SECONDS,
        state_ids=json.loads(STATE_IDS.read_text(encoding="utf-8")),
        space_kind="h3",
    )


def _literal(matrix: list, indent: int = 0) -> str:
    """Render the reference's tensor syntax with the nesting left intact."""
    if not isinstance(matrix[0], list):
        return "(" + ", ".join(map(str, matrix)) + ")"
    rows = [(" " * (indent + 2)) + _literal(row, indent + 2) for row in matrix]
    return "(\n" + ",\n".join(rows) + "\n" + " " * indent + ")"


def _replace_tensor(name: str, values: list) -> str:
    """Change one literal without altering axis declarations or provenance hints."""
    text = SOURCE.read_text(encoding="utf-8")
    start = text.index(f"\n{name}={{") + 1
    end = text.index("}", start) + 1
    body = _literal(values)
    if isinstance(values[0], list):
        body = body[1:-1]  # outer matrix delimiters are braces
    return text[:start] + f"{name}={{{body}}}" + text[end:]


def _rare_likelihood(A: list) -> list:
    """Combine the smallest allowed habitat and odor probabilities."""
    # A custom pair of independent 1/64 cues reaches 1/4096. The tighter
    # reference literal bound below must never round away that probability.
    rare = [row.copy() for row in A]
    for state, column in enumerate(zip(*A, strict=True)):
        habitat = [sum(column[i : i + 3]) for i in range(0, 12, 3)]
        odor = [sum(column[d::3]) for d in range(3)]
        if habitat == [0.75, 0.25, 0.0, 0.0]:
            habitat = [63 / 64, 1 / 64, 0.0, 0.0]
        if odor == [0.125, 0.75, 0.125]:
            odor = [1 / 64, 55 / 64, 1 / 8]
        for h, p in enumerate(habitat):
            for d, q in enumerate(odor):
                rare[3 * h + d][state] = p * q
    assert rare[3][0] == 1 / 4096
    return rare


def _edit(case: str, matrices: dict) -> tuple[str, list]:
    """Vary one tensor and keep the remaining reference inputs unchanged."""
    if case == "uniform_habit":
        return "E", [0.25] * 4
    if case == "weak_odor":
        # Marginalize each habitat's three outcomes, then use a common odor law.
        A = matrices["A"]
        return "A", [
            [sum(col) * p for col in zip(*A[i : i + 3], strict=True)]
            for i in range(0, 12, 3)
            for p in (0.5, 0.25, 0.25)
        ]
    if case == "rare_cue":
        return "A", _rare_likelihood(matrices["A"])
    if case == "signed_preferences":
        return "C", [-8.0, 0.25, 1.5] * 3 + [-8.0, 0.25, 8.0]
    # Blocking upstream and turn makes the sea absorbing. Blocking all four
    # actions gives identity transitions everywhere.
    fixed = {"no_upstream": 2, "stationary": 4}[case]
    return "B", [
        [row[: 4 - fixed] + [float(i == j)] * fixed for j, row in enumerate(plane)]
        for i, plane in enumerate(matrices["B"])
    ]


def _check_starting_cues(matrices: dict, *, weak: bool) -> None:
    """Check the teaching example on exported probabilities using exact arithmetic."""
    prior = matrices["D"]
    assert prior == [0.75, 0.25] + [0.0] * 24
    first = (Fraction(18, 19), Fraction(1, 19))
    for cue, evidence, posterior in (
        (1, Fraction(19 if weak else 57, 128), first),
        (4, Fraction(3 if weak else 9, 32), (Fraction(1, 2), Fraction(1, 2))),
        (7, Fraction(1 if weak else 3, 128), (0, 1)),
    ):
        joint = [
            Fraction(p) * Fraction(a)
            for p, a in zip(prior, matrices["A"][cue], strict=True)
        ]
        assert sum(joint) == evidence, cue
        assert tuple(mass / evidence for mass in joint[:2]) == posterior, cue
    # The upstream slice maps the first posterior to the next prior. This
    # checks the orientation and position of action 2 for each odor law.
    q0, q1 = first
    forecast = [
        Fraction(row[0][2]) * q0 + Fraction(row[1][2]) * q1 for row in matrices["B"]
    ]
    assert forecast == [Fraction(9, 19), Fraction(1, 2), Fraction(1, 38)] + [0] * 23
    # Creek cues exist in the model but have no support at the start.
    for likelihood in matrices["A"][9:12]:
        assert any(likelihood)
        assert not any(p and a for p, a in zip(prior, likelihood, strict=True))


# The six-case GEO design reuses four models in distinct agent/process roles.
_GEO_SOURCES = {
    "uniform_habit": "4a88b6cb29562db5ee166578a1f427b7896da3164f21d2d5ebb38fca4510bd4c",
    "weak_odor": "23e2d67648f65d5f4f4cdf2e68375c2642163a34346743da0283510992c2b2f1",
    "no_upstream": "0d4e90f6af1c307c972bf753c4c377528ba5bb2cdb4babd1168c30572c1a3002",
}


@pytest.mark.needs_h3
@pytest.mark.parametrize(
    "case", ["reference", *_GEO_SOURCES, "rare_cue", "signed_preferences", "stationary"]
)
def test_homeward_export(case: str) -> None:
    """Match the whole API export including cell order, timing and source digests."""
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    source = SOURCE.read_text(encoding="utf-8")
    if case != "reference":
        name, values = _edit(case, expected["matrices"])
        source = _replace_tensor(name, values)
        digest = hashlib.sha256(source.encode()).hexdigest()
        if case in _GEO_SOURCES:
            assert digest == _GEO_SOURCES[case]
        expected["matrices"][name] = values
        expected["provenance"]["source_sha256"] = digest
    artifact = _export(source)
    assert artifact == expected
    assert artifact["dimensions"] == {"states": 26, "observations": 12, "actions": 4}
    if case == "reference":
        assert (
            artifact["provenance"]["source_sha256"]
            == hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        )
    matrices = artifact["matrices"]
    if case in {"reference", "weak_odor"}:
        _check_starting_cues(matrices, weak=case == "weak_odor")
    if case in {"no_upstream", "stationary"}:
        assert matrices["B"][0][0] == [1.0] * 4


@pytest.mark.needs_h3
def test_homeward_shared_cues_diverge_at_step_nine() -> None:
    """Replay a fixed prefix of the seed-7 reference process in exact arithmetic."""
    reference = _export()["matrices"]
    name, values = _edit("weak_odor", reference)
    weak = _export(_replace_tensor(name, values))["matrices"]
    assert reference["D"] == weak["D"]
    assert reference["B"] == weak["B"]

    # Hold observations and the nine intervening actions fixed. No sampling
    # or policy optimization is needed to compare the two filters.
    cues = (1, 4, 4, 0, 5, 4, 4, 4, 11, 7)

    def replay(likelihood: list, last_evidence: Fraction) -> list[list[Fraction]]:
        prior = list(map(Fraction, reference["D"]))
        history = []
        for t, cue in enumerate(cues):
            assert (prior[9] > 0) == (t == 9)
            joint = [
                p * Fraction(a) for p, a in zip(prior, likelihood[cue], strict=True)
            ]
            evidence = sum(joint)
            assert evidence > 0
            posterior = [mass / evidence for mass in joint]
            history.append(posterior)
            if t == len(cues) - 1:
                assert evidence == last_evidence
                break
            prior = [
                sum(
                    (
                        Fraction(actions[2]) * q
                        for actions, q in zip(row, posterior, strict=True)
                    ),
                    Fraction(0),
                )
                for row in reference["B"]
            ]
        return history

    reference_path = replay(reference["A"], Fraction(7838679, 13935616))
    weak_path = replay(weak["A"], Fraction(3, 16))
    assert reference_path[:9] == weak_path[:9]
    assert reference_path[9][9] == Fraction(7, 2612893)
    assert weak_path[9][9] == Fraction(7, 435488)


@pytest.mark.needs_h3
def test_cli_h3_export_matches_the_golden_artifact(tmp_path: Path) -> None:
    output = tmp_path / "cascadia.geo-infer.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "gnn.export.geo_infer",
            str(SOURCE),
            str(output),
            "--step-seconds",
            str(STEP_SECONDS),
            "--space-kind",
            "h3",
            "--state-ids",
            str(STATE_IDS),
        ],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        check=True,
        timeout=120,
    )
    assert output.read_bytes() == GOLDEN.read_bytes()


@pytest.mark.needs_h3
def test_b_axis_order_is_detected_from_the_data() -> None:
    model = extract_pomdp_from_content(
        SOURCE.read_text(encoding="utf-8"),
        strict_validation=True,
        on_error="raise",
        insert_default_c=False,
    )
    origin = model.matrix_provenance["B"]
    assert origin["detected_order"] == ["next_state", "previous_state", "action"]
    assert origin["contradiction"] is False
    assert origin["derived"] is False


@pytest.mark.needs_h3
def test_transposed_transition_literal_is_rejected() -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["matrices"]["B"]
    n = len(golden)
    swapped = [[golden[prev][nxt] for prev in range(n)] for nxt in range(n)]
    mutated = _replace_tensor("B", swapped)
    with pytest.raises(ValueError):
        _export(mutated)


def test_every_probability_literal_is_an_exact_small_dyadic() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    for name in ("A", "B", "D", "E"):
        start = text.index(f"\n{name}={{") + 1
        block = text[start : text.index("}", start)]
        for literal in re.findall(r"\d+\.\d+", block):
            denominator = Fraction(Decimal(literal)).denominator
            assert denominator & (denominator - 1) == 0 and denominator <= 64, (
                name,
                literal,
            )


@pytest.mark.needs_h3
def test_transitions_only_stay_or_move_to_h3_neighbors() -> None:
    import h3

    artifact = _export()
    ids = artifact["space"]["state_ids"]
    B = artifact["matrices"]["B"]
    for nxt, plane in enumerate(B):
        for prev, cell in enumerate(plane):
            if any(value > 0 for value in cell) and nxt != prev:
                assert h3.are_neighbor_cells(ids[prev], ids[nxt])
    assert {h3.get_resolution(cell) for cell in ids} == {8}


def test_notation_declares_its_own_time_step_and_space_kind() -> None:
    derived = derive_geo_metadata(SOURCE.read_text(encoding="utf-8"))
    assert derived["options"] == {
        "step_seconds": float(STEP_SECONDS),
        "space_kind": "h3",
    }
    record = derived["metadata_derivation"]
    assert record["step_seconds"]["derived"] is True
    assert record["space_kind"]["derived"] is True
    assert record["time_index"]["variable"] == "t"


@pytest.mark.needs_h3
@pytest.mark.parametrize(
    ("case", "reason"),
    [("uppercase", "canonical"), ("duplicate", "unique"), ("mixed", "resolution")],
)
def test_invalid_h3_identifiers_are_rejected(case: str, reason: str) -> None:
    """State IDs must be distinct, canonical and at a common H3 resolution."""
    import h3

    ids = json.loads(STATE_IDS.read_text(encoding="utf-8"))
    if case == "uppercase":
        ids[0] = ids[0].upper()
    elif case == "duplicate":
        ids[0] = ids[1]
    else:
        ids[0] = h3.cell_to_parent(ids[0], 7)
    with pytest.raises(ValueError, match=reason):
        build_geo_infer_artifact(
            SOURCE.read_text(encoding="utf-8"),
            step_seconds=STEP_SECONDS,
            state_ids=ids,
            space_kind="h3",
        )
