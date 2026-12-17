import copy

import numpy as np
import pytest

from gnn.render.rxinfer.factor_trace import lower_factor_trace


def contract_and_parameters():
    # Equal-width axes are intentional. An axis swap remains well-shaped.
    contract = {
        "state": {"z": 2},
        "observed": {"first": 2, "second": 2},
        "control": {"u": 2},
        "prior": {"z": "D"},
        "emission": {"first": ("A0", ["z"]), "second": ("A1", ["first", "z"])},
        "transition": {"z": ("B", ["z", "second", "u"])},
        "trace": {"first": [1, 0], "second": [0, 1], "u": [1, 0]},
    }
    b = np.empty((2, 2, 2, 2))
    for previous, observation, action in np.ndindex(2, 2, 2):
        p = (1 + previous + 2 * observation + 4 * action) / 10
        b[:, previous, observation, action] = [p, 1 - p]
    parameters = {
        "D": [0.75, 0.25],
        "A0": [[0.4, 0.8], [0.6, 0.2]],
        "A1": [[[0.1, 0.2], [0.3, 0.4]], [[0.9, 0.8], [0.7, 0.6]]],
        "B": b,
    }
    return contract, parameters


def test_same_slice_emission_and_previous_slice_transition():
    contract, parameters = contract_and_parameters()
    lowered = lower_factor_trace(parameters, contract)
    np.testing.assert_allclose(lowered["prior"], [0.75, 0.25])
    np.testing.assert_allclose(
        np.asarray(lowered["sensors"])[:, 0],
        [[0.6 * 0.3, 0.2 * 0.4], [0.4 * 0.9, 0.8 * 0.8]],
    )
    np.testing.assert_allclose(lowered["steps"], [[[0.5, 0.6], [0.5, 0.4]]])
    wrong_axis = copy.deepcopy(contract)
    wrong_axis["transition"]["z"][1][1:] = ["u", "second"]
    assert not np.allclose(
        lower_factor_trace(parameters, wrong_axis)["steps"], lowered["steps"]
    )
    wrong_time = copy.deepcopy(contract)
    wrong_time["trace"]["second"].reverse()
    assert not np.allclose(
        lower_factor_trace(parameters, wrong_time)["steps"], lowered["steps"]
    )


def test_forward_observation_parent_is_rejected():
    contract, parameters = contract_and_parameters()
    contract["emission"] = dict(reversed(list(contract["emission"].items())))
    with pytest.raises(ValueError, match="unavailable parents"):
        lower_factor_trace(parameters, contract)


def test_rounded_probability_columns_are_normalized_and_bad_columns_fail():
    contract, parameters = contract_and_parameters()
    parameters["A0"][0][0] += 0.0002
    lowered = lower_factor_trace(parameters, contract)
    assert lowered["sensors"][0][0][0] == pytest.approx(0.6 * 0.3 / 1.0002)
    parameters["A0"][0][0] += 0.1
    with pytest.raises(ValueError, match="column stochastic"):
        lower_factor_trace(parameters, contract)


def test_joint_state_order_cross_parent_and_parentless_transition():
    contract, parameters = contract_and_parameters()
    contract["state"]["w"] = 2
    contract["prior"]["w"] = "D_w"
    contract["transition"]["w"] = ("B_w", [])
    contract["transition"]["z"] = ("B_z", ["z", "w"])
    parameters["D_w"] = [0.5, 0.5]
    parameters["B_w"] = [0.8, 0.2]
    parameters["B_z"] = [
        [[0.1, 0.2], [0.3, 0.4]],
        [[0.9, 0.8], [0.7, 0.6]],
    ]
    lowered = lower_factor_trace(parameters, contract)
    assert lowered["state_order"] == ["z", "w"]
    assert lowered["state_assignments"] == [[0, 0], [0, 1], [1, 0], [1, 1]]
    np.testing.assert_allclose(lowered["prior"], [0.375, 0.375, 0.125, 0.125])
    np.testing.assert_allclose(
        lowered["steps"][0],
        [
            [0.08, 0.16, 0.24, 0.32],
            [0.02, 0.04, 0.06, 0.08],
            [0.72, 0.64, 0.56, 0.48],
            [0.18, 0.16, 0.14, 0.12],
        ],
    )


@pytest.mark.parametrize("group", ["Prior", "Emission", "Transition"])
def test_positive_products_that_underflow_are_rejected(group):
    contract, parameters = contract_and_parameters()
    tiny = [1e-200, 1.0]
    if group == "Emission":
        contract["emission"] = {"first": ("A0", []), "second": ("A1", [])}
        contract["trace"]["first"] = contract["trace"]["second"] = [0, 1]
        parameters["A0"] = tiny
        parameters["A1"] = tiny
    else:
        contract["state"]["w"] = 2
        contract["prior"]["w"] = "D_w"
        contract["transition"]["w"] = ("B_w", [])
        parameters["D_w"] = [0.5, 0.5]
        parameters["B_w"] = [0.5, 0.5]
        if group == "Prior":
            parameters["D"] = parameters["D_w"] = tiny
        else:
            contract["transition"]["z"] = ("B_z", [])
            parameters["B_z"] = parameters["B_w"] = tiny
    with pytest.raises(ValueError, match=f"{group}.*underflows binary64"):
        lower_factor_trace(parameters, contract)


def test_structural_zero_is_distinct_from_positive_underflow():
    contract, parameters = contract_and_parameters()
    contract["observed"]["third"] = 2
    contract["emission"] = {
        "first": ("A0", []),
        "second": ("A1", []),
        "third": ("A2", []),
    }
    contract["trace"].update(first=[0, 1], second=[0, 1], third=[0, 1])
    parameters["A0"] = parameters["A1"] = [1e-200, 1.0]
    parameters["A2"] = [0.0, 1.0]
    lowered = lower_factor_trace(parameters, contract)
    assert lowered["sensors"][0][0] == [0.0, 0.0]
    assert lowered["sensors"][1][0] == [1.0, 1.0]
