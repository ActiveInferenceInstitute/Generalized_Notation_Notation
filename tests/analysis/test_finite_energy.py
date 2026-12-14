"""Independent checks for the controlled asymmetric observation instrument."""

import math

import numpy as np
import pytest

from gnn.analysis import generalized_free_energy, observed_vfe, one_step_efe
from gnn.analysis.math_utils import (
    compute_expected_free_energy,
    compute_variational_free_energy,
)

A = np.array([[0.6, 0.1], [0.3, 0.2], [0.1, 0.7]])
B = np.array([[[0.9, 0.2], [0.4, 0.7]], [[0.1, 0.8], [0.6, 0.3]]])
P = np.array([0.25, 0.75])
Q = np.array([2 / 3, 1 / 3])
R = np.array([[11 / 15, 4 / 15], [11 / 30, 19 / 30]])
C = np.full(3, 1 / 3)
LOGITS = np.zeros(3)
FAIR = [0.5, 0.5]


def test_controlled_meter_observed_readings():
    old = [compute_variational_free_energy(np.array([o]), Q, A, P) for o in [0, 2]]
    np.testing.assert_allclose(old, [4.484731092123251] * 2, rtol=0, atol=1e-12)
    for o, target in [(0, 1.4916548767777167), (2, 2.0375244732446487)]:
        joint = P * A[o]
        z = joint.sum()
        posterior = joint / z
        assert observed_vfe(o, posterior, P, A) == pytest.approx(-math.log(z))
        value = observed_vfe(o, Q, P, A)
        assert value == pytest.approx(target, abs=1e-12)
        assert value == pytest.approx(Q @ np.log(Q / posterior) - math.log(z))


def test_controlled_meter_information_reverses_approximate_ranking():
    old = [compute_expected_free_energy(Q, A, B, LOGITS, i) for i in range(2)]
    costs = [one_step_efe(Q, A, B, i, preferences=C) for i in range(2)]
    assert old[0] < old[1] and costs[0] > costs[1]
    np.testing.assert_allclose(
        old, [1.6785274595862103, 1.7557700496654502], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        costs, [0.9104889793276354, 0.884990807105356], atol=1e-12, rtol=0
    )
    for i, r in enumerate(R):
        # Independent joint mutual information route with nonuniform preferences.
        joint = A * r
        y = joint.sum(axis=1)
        mi = (joint * np.log(joint / np.outer(y, r))).sum()
        c = np.array([0.1, 0.7, 0.2])
        expected = -y @ np.log(c) - mi
        assert one_step_efe(Q, A, B, i, preferences=c) == pytest.approx(expected)
        assert one_step_efe(
            Q, A, B, i, preference_logits=np.log(c) + 1000
        ) == pytest.approx(expected)


def test_policy_average_and_candidate_are_distinct():
    def g(beliefs):
        return generalized_free_energy(
            0,
            Q,
            P,
            A,
            B,
            policy_weights=Q,
            policy_prior=FAIR,
            future_beliefs=beliefs,
            preference_logits=LOGITS,
        )

    assert g(R) == pytest.approx(2.450277477629725, abs=1e-12)

    def constant(candidate):
        return generalized_free_energy(
            0,
            FAIR,
            FAIR,
            [FAIR, FAIR],
            np.full((2, 2, 1), 0.5),
            policy_weights=[1],
            policy_prior=[1],
            future_beliefs=[candidate],
            preferences=FAIR,
        )

    assert constant([1, 0]) - constant(FAIR) == pytest.approx(math.log(2))
    with pytest.raises(ValueError):
        g([FAIR])


def test_zero_support_and_extreme_log_weights():
    deterministic = np.eye(2)
    certain = np.array([1.0, 0.0])
    b = deterministic[:, :, None]
    assert observed_vfe(0, certain, certain, deterministic) == 0
    assert one_step_efe(certain, deterministic, b, 0, preferences=certain) == 0
    assert one_step_efe(
        certain, deterministic, b, 0, preference_logits=[-1000, 0]
    ) == pytest.approx(1000)
    with pytest.raises(ValueError, match="impossible"):
        observed_vfe(1, certain, certain, deterministic)
    with pytest.raises(ValueError, match="support"):
        observed_vfe(0, FAIR, certain, deterministic)
    with pytest.raises(ValueError, match="support"):
        one_step_efe(FAIR, deterministic, b, 0, preferences=certain)
    with pytest.raises(ValueError, match="support"):
        generalized_free_energy(
            0,
            certain,
            certain,
            deterministic,
            b,
            policy_weights=[1],
            policy_prior=[1],
            future_beliefs=[FAIR],
            preferences=FAIR,
        )


@pytest.mark.parametrize("bad", [-1, 3, True, 0.0, [0]])
def test_scalar_indices(bad):
    with pytest.raises(ValueError):
        observed_vfe(bad, Q, P, A)
    with pytest.raises(ValueError):
        one_step_efe(Q, A, B, bad, preferences=C)


@pytest.mark.parametrize(
    "bad",
    [
        [0, 0],
        [-1, 2],
        [0.6, 0.6],
        [np.nan, 1],
        [np.inf, 0],
        [[0.5, 0.5]],
        [True, 0],
        ["1", "0"],
    ],
)
def test_no_clipping_or_reshaping(bad):
    with pytest.raises(ValueError):
        one_step_efe(bad, A, B, 0, preferences=C)


@pytest.mark.parametrize(
    "prefs",
    [
        {},
        {"preferences": C, "preference_logits": LOGITS},
        {"preferences": LOGITS},
        {"preference_logits": [0, np.inf, 0]},
        {"preferences": FAIR},
    ],
)
def test_preference_contract(prefs):
    with pytest.raises(ValueError):
        one_step_efe(Q, A, B, 0, **prefs)


def test_axes_and_unselected_policy_validation():
    bad = B.copy()
    bad[0, 1, 1] = 0.1
    for a, b in [
        (A.T, B),
        (A, B.swapaxes(0, 1)),
        (A, B[:, :, 0]),
        (A, bad),
        (A[:2], B),
        (A, []),
    ]:
        with pytest.raises(ValueError):
            one_step_efe(Q, a, b, 0, preferences=C)


def test_policy_support_and_zero_weight_actions():
    def decision(prior, weights):
        return generalized_free_energy(
            0,
            Q,
            P,
            A,
            B,
            policy_weights=weights,
            policy_prior=prior,
            future_beliefs=R,
            preferences=C,
        )

    assert decision([1, 0], [1, 0]) == pytest.approx(
        observed_vfe(0, Q, P, A) + one_step_efe(Q, A, B, 0, preferences=C)
    )
    with pytest.raises(ValueError, match="support"):
        decision([1, 0], FAIR)
    with pytest.raises(ValueError, match="policy"):
        decision([1], FAIR)


def test_structural_zeros_differ_from_underflow():
    # An observation with tiny but positive evidence must survive a log calculation.
    q = [1, 0]
    assert observed_vfe(0, q, [1e-200, 1], [[1e-200, 0], [1, 1]]) == pytest.approx(
        400 * math.log(10)
    )
    with pytest.raises(ValueError, match="underflow"):
        one_step_efe(
            [1e-200, 1],
            np.eye(2),
            np.array([[[1e-200], [0]], [[1], [1]]]),
            0,
            preferences=FAIR,
        )
    with pytest.raises(ValueError, match="state"):
        observed_vfe(0, Q, [1], A)
    with pytest.raises(ValueError, match="A"):
        one_step_efe(Q, A, np.ones((1, 1, 1)), 0, preferences=C)
    with pytest.raises(ValueError, match="logit range"):
        one_step_efe(Q, A, B, 0, preference_logits=[1e308, 0, -1e308])
