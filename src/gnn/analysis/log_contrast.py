"""Decide finite rational linear combinations of real logarithms exactly."""

import math
from collections.abc import Iterable
from fractions import Fraction
from typing import Literal

_MAX_TERMS = 1024
_MAX_BITS = 4096
_MAX_POWER_BITS = 1_048_576


def _rational(value: int | Fraction) -> Fraction:
    if type(value) not in (int, Fraction):
        raise TypeError("expected int or Fraction")
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > _MAX_BITS:
        raise OverflowError("input exceeds the rational bit limit")
    return Fraction(value)


def exact_log_sign(
    terms: Iterable[tuple[int | Fraction, int | Fraction]],
) -> Literal[-1, 0, 1]:
    """Return the sign of sum(weight * log(argument)) without rounding.

    Use explicit integers or fractions. Zero times log zero contributes
    zero. Reject nonfinite terms, negative arguments and inexact inputs.
    The empty sum is zero. A resource limit raises OverflowError and gives
    no sign. Never interpret that exception as a tie.
    """
    grouped: dict[Fraction, Fraction] = {}
    scale = 1
    for count, (weight, argument) in enumerate(terms, 1):
        if count > _MAX_TERMS:
            raise OverflowError("too many logarithm terms")
        w, x = _rational(weight), _rational(argument)
        if x < 0 or (x == 0 and w != 0):
            raise ValueError("a nonzero term requires positive support")
        if not w or x == 1:
            continue
        scale = math.lcm(scale, w.denominator)
        if scale.bit_length() > _MAX_BITS:
            raise OverflowError("common denominator exceeds the bit limit")
        grouped[x] = grouped.get(x, Fraction(0)) + w

    # Multiplication by a positive common factor preserves the sign.
    powers = {
        x: w.numerator * (scale // w.denominator) for x, w in grouped.items() if w
    }
    if not powers:
        return 0
    divisor = math.gcd(*powers.values())
    reduced = [(x, k // divisor) for x, k in powers.items()]
    # Bound both integer products before exponentiation. For a positive
    # integer a, a**k has at most k * bit_length(a) bits when k >= 1.
    budget = sum(
        abs(k) * (x.numerator.bit_length() + x.denominator.bit_length())
        for x, k in reduced
    )
    if budget > _MAX_POWER_BITS:
        raise OverflowError("power products exceed the bit limit")
    left, right = 1, 1
    for x, k in reduced:
        a, b = x.numerator, x.denominator
        if k < 0:
            a, b = b, a
        left *= a ** abs(k)
        right *= b ** abs(k)
    return 1 if left > right else -1 if left < right else 0
