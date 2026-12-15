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


@pytest.mark.parametrize("offset", [0.0, 1e16, 1e17])
@pytest.mark.parametrize("readout", [None, np.eye(3)])
def test_sensing_gain_keeps_terminal_information_at_large_common_cost(offset, readout):
    # Half of the terminal events reveal the state. The other half erase it.
    b = np.array([[0.5, 0], [0, 0.5], [0.5, 0.5]])[:, :, None]
    v = evaluate_sensing(np.eye(2), b, [0.5, 0.5], [-offset, -offset, 0], F=readout)
    assert v.preference.gain == 0
    assert v.efe.gain == pytest.approx(-0.5 * math.log(2), abs=1e-14)
    assert v.efe.gain >= -v.mutual_information


@pytest.mark.parametrize("offset", [0.0, 1e16, 1e17])
def test_sensing_policy_preserves_entropy_advantage_at_large_common_cost(offset):
    b = np.array([[[0.5, 0.25]], [[0, 0.25]], [[0.5, 0.5]]])
    model = ([[1]], b, [1], [-offset, -offset, 0])
    v = evaluate_sensing(*model)
    assert v.efe.fixed_action == v.efe.actions[0] == 1
    assert v.preference.fixed_action == v.preference.actions[0] == 0
    assert v.efe.gain == 0
    assert v.action_posterior[0, 1] == pytest.approx(
        math.sqrt(2) / (1 + math.sqrt(2)), abs=1e-14
    )

    # When a habit excludes a cheaper action, center again on supported choices.
    b = np.concatenate([b, np.array([[[0]], [[0]], [[1]]])], axis=2)
    v = evaluate_sensing([[1]], b, [1], model[-1], habits=[0.5, 0.5, 0])
    np.testing.assert_allclose(
        v.action_posterior,
        [[1 / (1 + math.sqrt(2)), math.sqrt(2) / (1 + math.sqrt(2)), 0]],
    )
    hot = evaluate_sensing(*model, habits=[0.6, 0.4], precision=0)
    np.testing.assert_allclose(hot.action_posterior, [[0.6, 0.4]])


def test_preference_contrast_keeps_small_difference_beside_common_cost():
    # The last two outcomes cost one nat apart, on top of a shared 5e16 nats.
    b = np.array([[[0.5, 0.5]], [[0.5, 0]], [[0, 0.5]]])
    v = evaluate_sensing([[1]], b, [1], [-1e17, -1, 0])
    assert v.preference.fixed_action == v.efe.fixed_action == 1
    assert v.action_posterior[0, 1] == pytest.approx(1 / (1 + math.exp(-0.5)))


@pytest.mark.parametrize("outlier", [-1e17, 1e17])
def test_contingent_gain_retains_both_preference_and_information_differences(outlier):
    # The first outcome's probability is independent of the action and report.
    keep = np.array([[0.5, 0.5], [0.5, 0], [0, 0.5]])
    b = np.stack([keep, keep[:, ::-1]], axis=2)
    v = evaluate_sensing(np.eye(2), b, [0.5, 0.5], [outlier, -1, 0])
    np.testing.assert_array_equal(v.preference.actions, [1, 0])
    np.testing.assert_array_equal(v.efe.actions, [1, 0])
    assert v.preference.gain == pytest.approx(0.25, abs=1e-14)
    assert v.efe.gain == pytest.approx(0.25 - 0.5 * math.log(2), abs=1e-14)


def test_explicit_control_value_still_accepts_six_arguments():
    row = np.array([2.0])
    v = ControlValue(row, row[None, :], 0, np.array([0]), 2.0, 1.5)
    assert v.gain == 0.5


@pytest.mark.parametrize("signal", [2.0**-20, 2.0**-36, 2.0**-56])
@pytest.mark.parametrize("excluded", [False, True])
def test_asymmetric_habits_retain_a_small_preference_signal(signal, excluded):
    # The first two actions have the same entropy. Their logits differ by signal/2
    # after expectation, giving unit log odds before the asymmetric habit.
    b = np.array([[[0.75, 0.25]], [[0.25, 0.75]]])
    habits = [0.8, 0.2]
    if excluded:
        b = np.concatenate([b, np.array([[[0.5]], [[0.5]]])], axis=2)
        habits.append(0.0)
    v = evaluate_sensing(
        [[1]], b, [1], [0, signal], habits=habits, precision=2 / signal
    )
    assert v.preference.fixed_action == 1
    assert v.efe.fixed_action == (2 if excluded else 1)
    assert v.action_posterior[0, 1] == pytest.approx(math.e / (4 + math.e), abs=1e-14)
    if excluded:
        assert v.action_posterior[0, 2] == 0


@pytest.mark.parametrize(
    "logits, laws, advantage",
    [
        # A large positive logit must not collapse two other distinct levels.
        ([1e17, 1, 0], [[0.5, 0.5], [0, 0.5], [0.5, 0]], 0.5),
        # Opposite extremes cancel, leaving one nat less a bit of information.
        ([-1e17, 1, 1e17], [[0.5, 0], [0, 1], [0.5, 0]], 1 - math.log(2)),
        # Subtracting eight rounds both large levels to the same float.
        ([1e17, 1e17 + 16, 8], [[0.5, 0], [0, 0.5], [0.5, 0.5]], 8.0),
        ([-1e17, -1e17 + 16, -8], [[0.5, 0], [0, 0.5], [0.5, 0.5]], 8.0),
    ],
)
def test_raw_logit_differences_survive_a_large_positive_extreme(
    logits, laws, advantage
):
    b = np.array(laws)[:, None, :]
    v = evaluate_sensing([[1]], b, [1], logits)
    assert v.preference.fixed_action == v.efe.fixed_action == 1
    assert v.action_posterior[0, 1] == pytest.approx(
        1 / (1 + math.exp(-advantage)), abs=1e-14
    )


@pytest.mark.parametrize("common", [-1e17, 0.0, 1e17])
def test_equal_logit_groups_do_not_depend_on_outcome_order(common):
    t = 2.0**-55
    a = np.array([0.5, t, t, t, t, 0.5 - 4 * t])
    b = a[[1, 2, 3, 4, 0, 5]]
    keep = np.stack([a, b], axis=1)
    transition = np.stack([keep, keep[:, ::-1]], axis=2)
    v = evaluate_sensing(np.eye(2), transition, [0.5, 0.5], [common] * 5 + [0])
    assert v.preference.gain == 0
    np.testing.assert_array_equal(v.preference.actions, [0, 0])
    np.testing.assert_allclose(v.action_posterior, 0.5, atol=1e-15, rtol=0)

    def entropy(x):
        return -math.fsum(x * np.log(x))

    assert v.efe.gain == pytest.approx(entropy(a) - entropy((a + b) / 2), abs=1e-14)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_cancelled_products_cannot_create_a_preference_advantage(explicit, sign):
    p = np.array([0.5, 0.375, 0.125])
    q = p[[1, 2, 0]]
    keep = np.stack([p, q], axis=1)
    b = np.stack([keep, keep[:, ::-1]], axis=2)
    z = sign * (1e17 + 16)
    # (p-q) . (-z,2z,z) is (-1+4-3) z/8, exactly zero.
    v = evaluate_sensing(
        np.eye(2), b, [0.5, 0.5], [-z, 2 * z, z], F=np.eye(3) if explicit else None
    )
    assert v.preference.gain == 0
    np.testing.assert_array_equal(v.preference.actions, [0, 0])
    np.testing.assert_allclose(v.action_posterior, 0.5, rtol=0, atol=1e-15)
    mixed = (p + q) / 2
    expected = math.fsum(mixed * np.log(mixed)) - math.fsum(p * np.log(p))
    assert v.efe.gain == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("power", [55, 58])
def test_small_mass_survives_an_equal_logit_group_and_mixing(explicit, power):
    t, unit = 2.0**-power, 2.0**-54
    p = np.array([0.5, t, 0.5 - unit, unit - t, 0.0])
    q = p[[0, 4, 2, 3, 1]]
    keep = np.stack([p, q], axis=1)
    b = np.stack([keep, keep[:, ::-1]], axis=2)
    # Rounding the group mass .5+t to .5 would erase a one-nat signal.
    v = evaluate_sensing(
        np.eye(2),
        b,
        [0.5, 0.5],
        [-1 / t, -1 / t, 0, 0, 0],
        F=np.eye(5) if explicit else None,
    )
    assert v.preference.gain == 0.5
    assert v.preference.fixed_action == 0
    np.testing.assert_array_equal(v.preference.actions, [1, 0])
    assert v.action_posterior[0, 1] == pytest.approx(1 / (1 + math.exp(-1)), abs=1e-14)
