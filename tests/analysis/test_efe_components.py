"""Independent finite-channel checks in nats, including noisy joint reports."""

import math

import numpy as np
import pytest

from gnn.analysis import EFEComponents, one_step_efe, one_step_efe_components

FAIR = [0.5, 0.5]
IDENTITY = np.eye(2)[:, :, None]


def _parity(e: float) -> np.ndarray:
    """Enumerate the independent report bit and the parity flip."""
    channel = np.zeros((4, 2))
    for state in range(2):
        for bit in range(2):
            for flip, weight in enumerate((1 - e, e)):
                report = state ^ bit ^ flip
                channel[2 * bit + report, state] += weight / 2
    return channel


def test_channel_information_is_joint():
    for i in range(129):
        e = i / 128
        a = _parity(e)
        entropy = -sum(x * math.log(x) for x in (e, 1 - e) if x)
        joint = one_step_efe_components(FAIR, a, IDENTITY, 0, preferences=[0.25] * 4)
        assert isinstance(joint, EFEComponents)
        assert joint.risk == pytest.approx(0, abs=1e-14)
        assert joint.ambiguity == pytest.approx(math.log(2) + entropy, abs=1e-14)
        assert joint.mutual_information == pytest.approx(
            math.log(2) - entropy, abs=1e-14
        )
        assert joint.preference_surprisal == pytest.approx(math.log(4), abs=1e-14)
        reports = a.reshape(2, 2, 2)
        separate = 0.0
        for axis in (0, 1):
            single = one_step_efe_components(
                FAIR, reports.sum(axis=axis), IDENTITY, 0, preferences=FAIR
            )
            assert single.mutual_information == pytest.approx(0, abs=1e-14)
            separate += single.total
        assert separate - joint.total == pytest.approx(
            joint.mutual_information, abs=1e-14
        )


def test_preference_margins_change_the_ranking():
    width = 1.9
    low = 1 / width
    fixed = np.array([low, 2 - low, 2 - low, low]) / 4
    free = np.array([low, low, width, 4 - 2 * low - width]) / 4
    a = _parity(0.25)
    for c, sign in ((fixed, 1), (free, -1)):
        assert np.all((4 * c >= low) & (4 * c <= width))
        terms = one_step_efe_components(FAIR, a, IDENTITY, 0, preferences=c)
        assert terms.total == one_step_efe(FAIR, a, IDENTITY, 0, preferences=c)
        assert sign * (math.log(4) - terms.total) > 0
        assert terms.preference_surprisal - terms.mutual_information == pytest.approx(
            terms.total, abs=1e-14
        )


def test_asymmetric_action_and_independent_posterior_kl():
    a = np.array([[0.6, 0.1], [0.3, 0.2], [0.1, 0.7]])
    b = np.array([[[0.9, 0.2], [0.4, 0.7]], [[0.1, 0.8], [0.6, 0.3]]])
    q = [2 / 3, 1 / 3]
    c = np.array([0.1, 0.4, 0.5])
    for u, r in enumerate((np.array([11, 4]) / 15, np.array([11, 19]) / 30)):
        y = a @ r
        posterior = a * r / y[:, None]
        info = y @ (posterior * np.log(posterior / r)).sum(axis=1)
        parts = one_step_efe_components(q, a, b, u, preference_logits=np.log(c))
        assert parts.mutual_information == pytest.approx(info, abs=1e-14)
        assert parts.risk == pytest.approx(y @ np.log(y / c), abs=1e-14)
        assert parts.total == pytest.approx(-y @ np.log(c) - info, abs=1e-14)


def test_zeros_and_large_shifts_do_not_create_information():
    q = [1, 0]
    parts = one_step_efe_components(q, np.eye(2), IDENTITY, 0, preferences=q)
    assert parts == EFEComponents(0, 0, 0, 0)
    costly = one_step_efe_components(
        q, np.eye(2), IDENTITY, 0, preference_logits=[-900, 900]
    )
    assert costly.total == costly.preference_surprisal == 1800
    assert costly.mutual_information == 0
    with pytest.raises(ValueError, match="support"):
        one_step_efe_components(q, np.eye(2), IDENTITY, 0, preferences=[0, 1])
    with pytest.raises(ValueError, match="exactly one"):
        one_step_efe_components(q, np.eye(2), IDENTITY, 0)
