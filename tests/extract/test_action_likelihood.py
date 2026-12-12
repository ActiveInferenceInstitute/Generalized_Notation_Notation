"""Extract action-conditioned likelihoods without guessing from equal extents."""

import logging

import pytest

from gnn.extract.pomdp_axes import ACTION_OBSERVATION_STATE, declared_a_order
from gnn.extract.pomdp_extractor import (
    GNNExtractionError,
    canonicalize_pomdp,
    extract_pomdp_from_content,
)
from gnn.extract.pomdp_stochastic import stochastic_diagnostics

ORDER = "a_tensor_order: action_observation_state"
CUBE = """## StateSpaceBlock
s[2,1,type=float]
o[2,1,type=int]
u[2,1,type=int]
A[2,2,2,type=float]

## ModelParameters
a_tensor_order: action_observation_state

## InitialParameterization
A={((0.9,0.2),(0.1,0.8)),((0.4,0.7),(0.6,0.3))}
"""


def test_equal_extents_preserve_source_order(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        spec = extract_pomdp_from_content(
            CUBE, on_error="raise", strict_probabilities=True
        )
    assert spec is not None and spec.matrix_provenance
    assert not caplog.records
    a = spec.matrix_provenance["A"]
    assert a["shape"] == a["declared_shape"] == [2, 2, 2]
    assert a["declared_order"] == ["action", "observation", "state"]
    assert (
        a["declared_order_explicit"] and a["stored_order"] == ACTION_OBSERVATION_STATE
    )
    assert a["observation_axis"] == 1 and not a["derived"]
    assert spec.A_matrix == [[[0.9, 0.2], [0.1, 0.8]], [[0.4, 0.7], [0.6, 0.3]]]
    canonical = canonicalize_pomdp(spec)
    assert canonical.A_matrix == spec.A_matrix
    assert canonical.matrix_provenance == spec.matrix_provenance


def test_equal_extent_transpose_cannot_choose_another_stochastic_axis() -> None:
    # Exchange action and outcome. The old observation axis still has unit mass.
    wrong = CUBE.replace("(0.1,0.8)),((0.4,0.7)", "(0.4,0.7)),((0.1,0.8)")
    with pytest.raises(GNNExtractionError, match=r"action=0, state=0.*sums to 1.3"):
        extract_pomdp_from_content(wrong, on_error="raise")


@pytest.mark.parametrize(
    ("original", "replacement", "code", "reason"),
    [
        (ORDER, "", "GNN-E002", "a_tensor_order"),
        (
            ORDER,
            ORDER + "\na_tensor_order: state_observation_action",
            "GNN-E002",
            "conflicting",
        ),
        (ORDER, "a_tensor_order: other\n" + ORDER, "GNN-E002", "conflicting"),
        (ORDER, "a_tensor_order: observation_action_state", "GNN-E002", "unsupported"),
        ("A[2,2,2", "A[2,2,3", "GNN-E002", "declared A shape"),
        ("u[2,1", "u[3,1", "GNN-E002", "[3, 2, 2]"),
        ("o[2,1", "o[4,1", "GNN-E002", "[2, 4, 2]"),
        ("s[2,1", "s[5,1", "GNN-E002", "[2, 2, 5]"),
        ("0.6,0.3", "0.6,", "GNN-E002", "ragged"),
        ("0.6,0.3", "0.6,0.4", "GNN-E007", "action=1, state=1"),
        ("0.6,0.3", "0.6,-0.3", "GNN-E007", "negative probability"),
        ("0.6,0.3", "0.6,1e309", "GNN-E007", "non-finite"),
        ("0.6,0.3", "0.6,True", "GNN-E007", "non-numeric"),
    ],
)
def test_action_fault_has_one_location_in_both_profiles(
    original: str, replacement: str, code: str, reason: str
) -> None:
    text = CUBE.replace(original, replacement)
    for all_tensors in (False, True):
        spec, errors = extract_pomdp_from_content(
            text, on_error="collect", strict_probabilities=all_tensors
        )
        assert spec is not None
        (error,) = errors
        assert error.code == code and reason in error.message
        assert error.section == "InitialParameterization"
        assert error.line == len(text.splitlines())
        assert [d.message for d in stochastic_diagnostics(spec)] == [error.message]


def test_order_comments_and_noncontradictory_repetition() -> None:
    body = "# a_tensor_order: ignored\n" + ORDER + " # declaration\n" + ORDER
    assert declared_a_order({}, section=body) == ACTION_OBSERVATION_STATE
    with pytest.raises(ValueError, match="conflicting"):
        declared_a_order(
            {"a_tensor_order": ACTION_OBSERVATION_STATE}, section="A_tensor_order: bad"
        )


def test_action_probability_tolerance_is_respected() -> None:
    text = CUBE.replace("0.6,0.3", "0.6,0.3000005")
    assert extract_pomdp_from_content(text, on_error="raise") is not None
    with pytest.raises(GNNExtractionError, match="GNN-E007"):
        extract_pomdp_from_content(text, on_error="raise", probability_atol=1e-8)


@pytest.mark.parametrize("name", ["A", "A_m0"])
def test_factored_likelihood_keeps_observation_first(name: str) -> None:
    # Two independent state parents. The first axis is the observed variable.
    text = CUBE.replace(ORDER, "").replace(
        "s[2,1,type=float]", "s_0[2,type=float]\ns_1[2,type=float]"
    )
    text = text.replace("(0.1,0.8)),((0.4,0.7)", "(0.4,0.7)),((0.1,0.8)")
    text = text.replace("A[", name + "[").replace("A=", name + "=")
    spec = extract_pomdp_from_content(text, on_error="raise", strict_probabilities=True)
    assert spec and spec.num_state_factors == 2 and spec.matrix_provenance
    assert "stored_order" not in spec.matrix_provenance[name]


def test_plain_matrix_preserves_legacy_probability_opt_in() -> None:
    text = """## StateSpaceBlock
s[2,1,type=float]
o[2,1,type=int]
A[2,2,type=float]
## InitialParameterization
A={(0.8,0.1),(0.2,0.9)}
"""
    spec = extract_pomdp_from_content(text, on_error="raise", strict_probabilities=True)
    assert spec and spec.A_matrix == [[0.8, 0.1], [0.2, 0.9]]
    bad = text.replace("0.9", "0.7")
    assert extract_pomdp_from_content(bad, on_error="raise") is not None
    with pytest.raises(GNNExtractionError, match="GNN-E007"):
        extract_pomdp_from_content(bad, strict_probabilities=True, on_error="raise")
    with pytest.raises(GNNExtractionError, match="GNN-E002"):
        extract_pomdp_from_content(
            text + "\n## ModelParameters\n" + ORDER, on_error="raise"
        )


def test_failed_literal_retains_one_parser_error() -> None:
    text = CUBE.replace("0.6,0.3", "0.6,invalid")
    for all_tensors in (False, True):
        _, errors = extract_pomdp_from_content(
            text, on_error="collect", strict_probabilities=all_tensors
        )
        assert [error.code for error in errors] == ["GNN-E006"]


@pytest.mark.parametrize("variable", ["u", "s", "o"])
def test_explicit_counts_do_not_mask_conflicting_variable(variable: str) -> None:
    text = CUBE.replace(
        ORDER, ORDER + "\nnum_hidden_states: 2\nnum_obs: 2\nnum_actions: 2"
    ).replace(f"{variable}[2,1", f"{variable}[3,1")
    for all_tensors in (False, True):
        _, errors = extract_pomdp_from_content(
            text, on_error="collect", strict_probabilities=all_tensors
        )
        (error,) = errors
        assert error.code == "GNN-E002" and "StateSpaceBlock" in error.message
