"""Consumer checks for a sensor whose response depends on the chosen action."""

from __future__ import annotations

import json
from fractions import Fraction as Q
from itertools import permutations, product
from pathlib import Path
from typing import Any

import pytest

from gnn.extract import main as extract_main
from gnn.model_record import main as record_main
from gnn.model_record import read_model
from gnn.render.pomdp_contract import (
    build_canonical_pomdp_spec,
    canonicalise_pymdp_likelihood_prior,
)

ACTIONS = range(6)
STATES = range(8)
ORDER = "a_tensor_order: action_observation_state"


def _low(u: int, s: int) -> Q:
    # docs/downstream/active-inference-power.md gives the independent derivation.
    h, c = s % 2, s // 2 % 2
    return h + (1 - 2 * h) * Q(20 + c + 2 * (u in (1, 3)), 25)


def _model() -> str:
    def literal(x: Any) -> str:
        if isinstance(x, list):
            return "(" + ",".join(map(literal, x)) + ")"
        return str(x)

    a = [
        [[float(abs(o - _low(u, s))) for s in STATES] for o in (0, 1)] for u in ACTIONS
    ]
    b = [[[int(i == j) for j in STATES] for i in STATES] for _ in ACTIONS]
    return f"""## GNNVersionAndFlags
GNN v1

## ModelName
Controlled sensor

## StateSpaceBlock
s[8,1,type=float]
o[2,1,type=int]
u[6,1,type=int]
A[6,2,8,type=float]
B[6,8,8,type=float]
C[2,type=float]
D[8,type=float]

## Connections
D>s
s-A
A-o
u>B
u>A

## InitialParameterization
A={{{literal(a)}}}
B={{{literal(b)}}}
C={{(0.0,0.0)}}
D={{{literal([0.125] * 8)}}}

## ModelParameters
{ORDER}
b_tensor_order: action_next_state_previous_state
"""


@pytest.fixture()
def sensor(tmp_path: Path) -> Path:
    path = tmp_path / "sensor.gnn.md"
    path.write_text(_model(), encoding="utf-8")
    return path


def test_public_readers_retain_conditionals(
    sensor: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = read_model(sensor)
    assert record["extraction_errors"] == []
    assert record["typecheck"]["valid"]
    assert extract_main([str(sensor), "--strict-probabilities", "--compact"]) == 0
    data = json.loads(capsys.readouterr().out)
    view = record["extraction"]
    assert data["matrices"]["A"] == view["A_matrix"] == view["matrices"]["A"]
    assert data["matrix_provenance"]["A"] == view["matrix_provenance"]["A"]
    assert data["matrix_provenance"]["A"]["observation_axis"] == 1
    assert data["matrix_provenance"]["A"]["stored_order"] == "action_observation_state"
    for u, s in product(ACTIONS, STATES):
        assert [Q(str(row[s])) for row in data["A_matrix"][u]] == [
            _low(u, s),
            1 - _low(u, s),
        ]


def test_state_only_sensor_keeps_the_two_axis_contract(
    sensor: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original = _model()
    start, end = original.index("A={"), original.index("\nB={")
    matrix = [[float(abs(o - _low(0, s))) for s in STATES] for o in (0, 1)]
    rows = ",".join("(" + ",".join(map(str, row)) + ")" for row in matrix)
    text = original[:start] + "A={" + rows + "}" + original[end:]
    text = text.replace("A[6,2,8,", "A[2,8,").replace(ORDER, "").replace("u>A", "")
    sensor.write_text(text, encoding="utf-8")
    record = read_model(sensor)
    assert record["extraction_errors"] == []
    assert record["typecheck"]["valid"]
    assert extract_main([str(sensor), "--strict-probabilities", "--compact"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["A_matrix"] == record["extraction"]["A_matrix"] == matrix


@pytest.mark.parametrize(
    ("old", "new", "code"),
    [
        (ORDER, "", "GNN-E002"),
        (ORDER, ORDER + "\na_tensor_order: observation_state_action", "GNN-E002"),
        ("0.8,0.2", "0.75,0.2", "GNN-E007"),
        ("0.8,0.2", "1e309,0.2", "GNN-E007"),
        (ORDER, ORDER + "\nnum_obs: 5", "GNN-E002"),
        (ORDER, ORDER + "\nnum_actions: 7", "GNN-E002"),
        (ORDER, ORDER + "\nnum_hidden_states: 7", "GNN-E002"),
        (ORDER, ORDER + "\nn_obs: 5\nnum_obs: 2", "GNN-E002"),
    ],
)
def test_strict_extract_and_model_record_report_same_fault(
    sensor: Path, capsys: pytest.CaptureFixture[str], old: str, new: str, code: str
) -> None:
    text = _model()
    assert old in text
    sensor.write_text(text.replace(old, new, 1), encoding="utf-8")
    assert extract_main([str(sensor), "--strict-probabilities", "--compact"]) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == code
    record = read_model(sensor)
    assert any(
        code in item and error["message"] in item
        for item in record["extraction_errors"]
    )
    assert any(code in item for item in record["typecheck"]["errors"])
    assert record_main([str(sensor), "--compact"]) == 1
    wire = json.loads(capsys.readouterr().out)
    assert not wire["compliant"]
    assert wire["extraction_errors"] == record["extraction_errors"]
    assert json.dumps(wire, allow_nan=False)
    if "1e309" in new:
        assert wire["extraction"] is None


def test_state_only_backends_refuse_controlled_sensor(sensor: Path) -> None:
    data = read_model(sensor)["extraction"]
    initial = data["matrices"]
    options = data["model_parameters"]
    with pytest.raises(ValueError, match="unsupported-action-likelihood"):
        build_canonical_pomdp_spec(
            {"initialparameterization": initial, "model_parameters": options}
        )
    with pytest.raises(ValueError, match="unsupported-action-likelihood"):
        canonicalise_pymdp_likelihood_prior(initial, options)
    # Selecting an action explicitly gives an ordinary two-axis observation kernel.
    for u in ACTIONS:
        matrix, _, _ = canonicalise_pymdp_likelihood_prior(
            {**initial, "A": initial["A"][u]}, {}
        )
        assert matrix.tolist() == initial["A"][u]


def test_product_mixing_and_state_dependent_action_couplings(sensor: Path) -> None:
    a = read_model(sensor)["extraction"]["A_matrix"]
    low = [[Q(str(x)) for x in block[0]] for block in a]
    d = [Q(s + 1, 36) for s in STATES]
    w = [Q(u + 1, 21) for u in ACTIONS]
    by_slice = sum(w[u] * sum(d[s] * low[u][s] for s in STATES) for u in ACTIONS)
    by_joint = sum(d[s] * w[u] * _low(u, s) for u, s in product(ACTIONS, STATES))
    assert by_slice == by_joint
    independent = sum(low[u][s] for u, s in product((0, 1), STATES)) / 16
    assert independent == Q(1, 2)
    for choose, delta in [
        (lambda s: 1 - s % 2, Q(1, 25)),
        (lambda s: s % 2, -Q(1, 25)),
        (lambda s: s // 2 % 2, Q(0)),
    ]:
        assert sum(choose(s) for s in STATES) == 4
        assert sum(low[choose(s)][s] for s in STATES) / 8 - independent == delta
    # Reorder the physical storage and transport the action weights with it.
    for order in permutations(ACTIONS):
        moved = [low[i] for i in order]
        mass = [w[i] for i in order]
        assert all(moved[order.index(u)] == low[u] for u in ACTIONS)
        assert (
            sum(mass[i] * d[s] * moved[i][s] for i, s in product(ACTIONS, STATES))
            == by_joint
        )
