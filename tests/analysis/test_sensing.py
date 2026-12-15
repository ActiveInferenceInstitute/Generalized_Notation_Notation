"""Check sensing followed by control against a joint distribution over four axes."""

import math
from itertools import product

import numpy as np
import pytest

from gnn.analysis import ControlValue, SensingResult, evaluate_sensing

# Two actions either preserve or exchange the states.
SWITCH = np.stack([np.eye(2), np.eye(2)[::-1]], axis=2)


def test_joint_enumeration_and_contingent_plans():
    # Distinct state and next-state axes, unequal report weights, noisy outcomes.
    a = np.array([[0.5, 0], [0.2, 0.1], [0.3, 0.9]])
    b = np.array(
        [
            [[0.9, 0.1], [0, 0.5]],
            [[0.1, 0.6], [0.8, 0.1]],
            [[0, 0.3], [0.2, 0.4]],
        ]
    )
    d = [0.6, 0.4]
    c = [0.5, 0.25, 0.2, 0.05]
    f = np.array([[0.9, 0, 0], [0.1, 0.4, 0.2], [0, 0.6, 0.3], [0, 0, 0.5]])
    habits = [0.1, 0.9]
    gamma = 2.5
    result = evaluate_sensing(a, b, d, np.log(c), F=f, habits=habits, precision=gamma)
    assert isinstance(result, SensingResult)

    # For each intervention u, sum paths (report, state, next state, outcome).
    joint = np.zeros((2, 3, 2, 3, 4))
    for u, r, s, n, o in np.ndindex(joint.shape):
        joint[u, r, s, n, o] = d[s] * a[r, s] * b[n, s, u] * f[o, n]
    rs = joint[0].sum(axis=(2, 3))
    evidence = rs.sum(axis=1)
    info = sum(
        rs[r, s] * math.log(rs[r, s] / (evidence[r] * d[s]))
        for r, s in np.ndindex(rs.shape)
        if rs[r, s]
    )
    np.testing.assert_allclose(result.evidence, evidence)
    np.testing.assert_allclose(result.posterior, rs / evidence[:, None])
    assert result.mutual_information == pytest.approx(info, abs=1e-14)

    def costs(joint_outcomes):
        # Alternate EFE decomposition via the (next state, outcome) joint.
        p_n, p_o = joint_outcomes.sum(axis=1), joint_outcomes.sum(axis=0)
        loss = -sum(p * math.log(ref) for p, ref in zip(p_o, c, strict=True))
        gain = sum(
            mass * math.log(mass / (p_n[n] * p_o[o]))
            for (n, o), mass in np.ndenumerate(joint_outcomes)
            if mass
        )
        return loss, loss - gain

    fixed = np.array([costs(paths.sum(axis=(0, 1))) for paths in joint])
    conditional = np.array(
        [
            [costs(paths[r].sum(axis=0) / p) for paths in joint]
            for r, p in enumerate(evidence)
        ]
    )
    for k, value in enumerate((result.preference, result.efe)):
        assert isinstance(value, ControlValue)
        np.testing.assert_allclose(value.fixed_costs, fixed[:, k])
        np.testing.assert_allclose(value.conditional_costs, conditional[:, :, k])
        score, plan = min(
            (sum(evidence[r] * conditional[r, u, k] for r, u in enumerate(us)), us)
            for us in product(range(2), repeat=3)
        )
        assert value.fixed_action == np.argmin(fixed[:, k])
        assert value.fixed == pytest.approx(min(fixed[:, k]), abs=1e-14)
        np.testing.assert_array_equal(value.actions, plan)
        assert value.observed == pytest.approx(score, abs=1e-14)
        assert value.gain == pytest.approx(min(fixed[:, k]) - score, abs=1e-14)

    weights = habits * np.exp(-gamma * conditional[:, :, 1])
    np.testing.assert_allclose(
        result.action_posterior, weights / weights.sum(axis=1)[:, None]
    )


def test_information_and_control_value_can_differ_in_sign():
    result = evaluate_sensing(np.eye(2), SWITCH, [0.5, 0.5], [1, 0])
    assert result.mutual_information == pytest.approx(math.log(2))
    assert result.preference.gain == pytest.approx(0.5)
    assert result.efe.gain == pytest.approx(0.5 - math.log(2))
    assert result.efe.fixed_action == result.preference.fixed_action == 0
    np.testing.assert_array_equal(result.efe.actions, [0, 1])
    np.testing.assert_array_equal(result.preference.actions, [0, 1])
    p = 1 / (1 + math.exp(-1))
    np.testing.assert_allclose(result.action_posterior, [[p, 1 - p], [1 - p, p]])


def test_unreachable_reports_have_no_action_or_posterior():
    a = [[0.25, 0], [0, 1], [0.75, 0], [0, 0]]
    result = evaluate_sensing(a, SWITCH, [1, 0], [0, 0])
    np.testing.assert_allclose(result.evidence, [0.25, 0, 0.75, 0])
    np.testing.assert_allclose(result.posterior, [[1, 0], [0, 0], [1, 0], [0, 0]])
    np.testing.assert_allclose(
        result.action_posterior, [[0.5, 0.5], [0, 0], [0.5, 0.5], [0, 0]]
    )
    assert result.mutual_information == 0
    for value in (result.preference, result.efe):
        assert value.fixed_action == 0
        np.testing.assert_array_equal(value.actions, [0, -1, 0, -1])
        np.testing.assert_array_equal(value.conditional_costs[[1, 3]], 0)
        assert value.gain == pytest.approx(0, abs=1e-14)


def test_precision_and_habits_affect_only_the_soft_posterior():
    # At high precision the best action can be excluded by a zero habit.
    model = (np.eye(2), SWITCH, [0.25, 0.75], [900, -900])
    cold = evaluate_sensing(*model, habits=[0, 1], precision=1e308)
    hot = evaluate_sensing(*model, habits=[0.6, 0.4], precision=0)
    explicit = evaluate_sensing(*model, F=np.eye(2), precision=1e308)
    np.testing.assert_array_equal(cold.action_posterior, [[0, 1], [0, 1]])
    np.testing.assert_allclose(hot.action_posterior, [[0.6, 0.4], [0.6, 0.4]])
    np.testing.assert_array_equal(explicit.action_posterior, np.eye(2))
    for result in (hot, cold, explicit):
        np.testing.assert_array_equal(result.efe.actions, [0, 1])
        np.testing.assert_array_equal(
            result.efe.conditional_costs, [[0, 1800], [1800, 0]]
        )
        assert result.efe.fixed_action == 1
        assert result.efe.observed == 0
        assert result.preference.fixed == 450


@pytest.mark.parametrize(
    ("key", "invalid", "reason"),
    [
        ("A", [[1, 0]], "sum"),
        ("A", [[1]], "state"),
        ("B", [[[1, 1]]], "state"),
        ("B", [[[1, 0], [1, 1]]], "sum"),
        ("D", [False, 1], "real"),
        ("C", [0], "preference"),
        ("C", [0, -np.inf], "finite"),
        ("F", [[1]], "next"),
        ("F", [[1, 0]], "sum"),
        ("habits", [1], "habit"),
        ("habits", [1, 1], "sum"),
        ("precision", True, "real"),
        ("precision", -1, "nonnegative"),
        ("precision", np.nan, "finite"),
        ("precision", [1], "rank"),
    ],
)
def test_invalid_model_or_policy(key, invalid, reason):
    kwargs = dict(A=np.eye(2), B=SWITCH, D=[0.5, 0.5], C=[0, 1])
    kwargs[key] = invalid
    with pytest.raises(ValueError, match=reason):
        evaluate_sensing(**kwargs)


def test_lost_joint_support_is_distinct_from_an_impossible_report():
    tiny = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match="underflow"):
        evaluate_sensing([[tiny, 1], [1, 0]], SWITCH, [0.25, 0.75], [0, 1])
