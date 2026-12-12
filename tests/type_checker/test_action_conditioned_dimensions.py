"""Action-leading A[action, obs, state] and B[action, next, prev] layouts.

Downstream models (active_inference_power ``reference_action_loop``) declare
the control axis first. A storage declaration takes precedence over shape
inference. The dimension-only API still supports incomplete specifications.
"""

from __future__ import annotations

import pytest

from gnn.type_checker import GNNTypeChecker
from gnn.type_checker.checking.dimensions import validate_dimension_compatibility


def _check(**variables: list[int]) -> list[str]:
    return list(validate_dimension_compatibility(variables)["issues"])


def test_action_leading_a_and_b_are_accepted() -> None:
    assert (
        _check(s=[8, 1], o=[2, 1], u=[6, 1], A=[6, 2, 8], B=[6, 8, 8], C=[2], D=[8])
        == []
    )


def test_action_leading_a_with_wrong_state_axis_still_fails() -> None:
    issues = _check(s=[8, 1], o=[2, 1], u=[6, 1], A=[6, 2, 7], B=[6, 8, 8], C=[2])
    assert any(
        "A's columns must equal the number of hidden states" in i for i in issues
    )


def test_leading_axis_must_match_a_declared_action() -> None:
    # Without a control variable of size 6, A[6,2,8] is not read action-leading.
    issues = _check(s=[8, 1], A=[6, 2, 8], B=[8, 8, 6])
    assert any("A's columns" in i for i in issues)


def test_canonical_reading_wins_when_it_fits() -> None:
    # A[obs=2, states=3, 2] with u[2]: canonical fits, so C is compared with 2.
    assert _check(s=[3, 1], u=[2, 1], A=[2, 3, 2], B=[3, 3, 2], C=[2]) == []
    issues = _check(s=[3, 1], u=[2, 1], A=[2, 3, 2], B=[3, 3, 2], C=[3])
    assert any("Preference vector C[3]" in i for i in issues)


def test_canonical_models_are_unchanged() -> None:
    assert _check(s=[3, 1], A=[4, 3], B=[3, 3, 2], C=[4], D=[3]) == []
    issues = _check(s=[3, 1], A=[4, 2], B=[3, 4, 2])
    assert any("A's columns" in i for i in issues)
    assert any("first two dimensions must match" in i for i in issues)


_MODEL = """## GNNVersionAndFlags
GNN v1

## ModelName
Action-conditioned probe

## StateSpaceBlock
s[3,1,type=float]
o[2,1,type=int]
u[2,1,type=int]
A[2,2,3,type=float]
B[2,3,3,type=float]
C[2,type=float]
D[3,type=float]

## Connections
D>s
s-A
A-o
u>B
u>A

## InitialParameterization
A={((0.9,0.5,0.1),(0.1,0.5,0.9)),((0.5,0.5,0.5),(0.5,0.5,0.5))}
B={((1.0,0.0,0.0),(0.0,1.0,0.0),(0.0,0.0,1.0)),((0.0,0.0,1.0),(1.0,0.0,0.0),(0.0,1.0,0.0))}
C={(0.0,1.0)}
D={(0.333,0.333,0.334)}

## ModelParameters
a_tensor_order: action_observation_state
"""


def test_type_checker_accepts_action_conditioned_model() -> None:
    for strict in (False, True):
        result = GNNTypeChecker(strict_mode=strict).validate_content(_MODEL)
        assert result["errors"] == [], result["errors"]


_ORDER = "a_tensor_order: action_observation_state"


@pytest.mark.parametrize(
    ("text", "code"),
    [
        (_MODEL.replace(_ORDER, ""), "GNN-E002"),
        (
            _MODEL.replace(_ORDER, "").replace(
                "s[3,1", "s_prime[3,1,type=float]\ns[3,1"
            ),
            "GNN-E002",
        ),
        (
            _MODEL.replace(
                _ORDER, _ORDER + "\na_tensor_order: observation_state_action"
            ),
            "GNN-E002",
        ),
        (_MODEL.replace("u[2,1", "u[7,1"), "GNN-E002"),
        (_MODEL.replace("o[2,1", "o[7,1"), "GNN-E002"),
        (_MODEL.replace("0.9,0.5", "0.7,0.5"), "GNN-E007"),
    ],
)
def test_declared_sensor_fault_is_reported_in_both_modes(text: str, code: str) -> None:
    for strict in (False, True):
        check = GNNTypeChecker(strict_mode=strict).validate_content(text)
        assert not check["valid"]
        assert any(code in message for message in check["errors"])


def test_explicit_order_wins_when_observation_and_state_widths_match() -> None:
    # A[4,2,2] has two equally plausible state axes. Shape inference alone
    # would assign four outcomes and reject the valid binary preference.
    dims = {"A": [4, 2, 2], "s": [2, 1], "u": [4, 1], "o": [2, 1], "C": [2]}
    check = validate_dimension_compatibility(
        dims,
        b_evidence={"model_parameters": {"a_tensor_order": "action_observation_state"}},
    )
    assert check["compatible"], check["issues"]
