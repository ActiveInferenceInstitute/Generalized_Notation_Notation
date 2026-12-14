"""Compare exact signs with proofs by cancellation and by rational power products."""

from fractions import Fraction as F

import pytest

from gnn.analysis import exact_log_sign


def _parity_terms(e: F, ratios: tuple[F, ...]) -> list[tuple[F, F]]:
    # Each separate outcome is fair. The joint predictive law is uniform.
    return [
        (F(1), F(2)),
        (e, e),
        (1 - e, 1 - e),
        *((F(1, 4), ratio) for ratio in ratios),
    ]


def test_quarter_noise_changes_order_with_the_preference_family():
    u = F(19, 10)
    low = 1 / u
    fixed = (low, 2 - low, 2 - low, low)
    free = (low, low, u, 4 - 2 * low - u)
    for ratios, expected in ((fixed, 1), (free, -1)):
        assert sum(ratios) == 4 and min(ratios) >= low and max(ratios) <= u
        assert exact_log_sign(_parity_terms(F(1, 4), ratios)) == expected


def test_rational_brackets_too_narrow_to_use_float_subtraction():
    for e, width, expected in (
        (F(17, 64), F(513672642067243, 281474976710656), 1),
        (F(45, 128), F(24867367490067, 17592186044416), -1),
    ):
        lo = 1 / width
        gap = _parity_terms(e, (lo, 2 - lo, 2 - lo, lo))
        assert exact_log_sign(gap) == expected
        assert exact_log_sign((-c, x) for c, x in reversed(gap)) == -expected


def test_empty_support_convention_and_an_exact_tie():
    assert exact_log_sign([]) == 0
    assert exact_log_sign([(0, 0), (F(-5, 7), 1)]) == 0
    assert exact_log_sign([(F(1, 3), F(4, 9)), (F(-2, 3), F(2, 3))]) == 0
    for i in range(129):
        gap = _parity_terms(F(i, 128), (F(1),) * 4)
        assert exact_log_sign(gap) == int(i != 64)


def test_positive_scaling_and_combining_like_terms_before_powering():
    large = 2**4095
    assert exact_log_sign([(large, 4), (-large, 2)]) == 1
    assert exact_log_sign([(large, 3), (1, F(2, 3)), (-large, 3)]) == -1


@pytest.mark.parametrize("value", [True, 0.1, float("nan"), "2", 1j])
def test_require_exact_inputs(value):
    with pytest.raises(TypeError):
        exact_log_sign([(value, 2)])
    with pytest.raises(TypeError):
        exact_log_sign([(1, value)])


@pytest.mark.parametrize("coefficient,argument", [(0, -1), (1, -1), (1, 0), (-1, 0)])
def test_reject_invalid_support(coefficient, argument):
    with pytest.raises(ValueError):
        exact_log_sign([(coefficient, argument)])


def test_refuse_excessive_work_instead_of_reporting_a_tie():
    with pytest.raises(OverflowError, match="power"):
        exact_log_sign([(10**50, 2), (-1, 3)])
    with pytest.raises(OverflowError, match="terms"):
        exact_log_sign((0, 0) for _ in range(1025))
    with pytest.raises(OverflowError, match="input"):
        exact_log_sign([(1, 1 << 4096)])
    with pytest.raises(OverflowError, match="denominator"):
        exact_log_sign([(F(1, 2**4095), 2), (F(1, 3**2000), 3)])
