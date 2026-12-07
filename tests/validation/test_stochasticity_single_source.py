"""core-017: one implementation per stochasticity concept, one model tolerance."""

from __future__ import annotations

import math

from gnn.extract import pomdp_axes, pomdp_stochastic
from gnn.type_checker.checking import STOCHASTICITY_TOLERANCE, slice_margins_stochastic
from gnn.type_checker.checking.dimensions import _b_orientation_verdict
from gnn.validation.orientation import _classify_slice


def test_model_tolerances_agree() -> None:
    assert pomdp_stochastic.DEFAULT_ATOL == pomdp_axes.DEFAULT_ATOL
    assert pomdp_axes.DEFAULT_ATOL == STOCHASTICITY_TOLERANCE


def test_extract_checks_share_one_axis_sum() -> None:
    assert pomdp_stochastic._worst_axis_sum is pomdp_axes.worst_axis_sum


def test_axis_sum_reports_first_bad_fibre_and_rejects_nan() -> None:
    columns = [[0.9, 0.2], [0.1, 0.8]]
    assert pomdp_axes.worst_axis_sum(columns, [2, 2], 0) is None
    index, total = pomdp_axes.worst_axis_sum(columns, [2, 2], 1)
    assert index == (0,) and math.isclose(total, 1.1)
    assert pomdp_axes.worst_axis_sum([[math.nan], [1.0]], [2, 1], 0) is not None


def test_both_orientation_checkers_use_the_same_margin_test() -> None:
    column = [[0.9, 0.2], [0.1, 0.8]]
    row = [[0.9, 0.1], [0.2, 0.8]]
    doubly = [[0.5, 0.5], [0.5, 0.5]]
    assert slice_margins_stochastic(column) == (False, True)
    assert slice_margins_stochastic(row) == (True, False)
    assert slice_margins_stochastic(doubly) == (True, True)
    assert _b_orientation_verdict(column) == "column"
    assert _b_orientation_verdict(row) == "row"
    assert _b_orientation_verdict(doubly) == "doubly"
    assert [_classify_slice(m) for m in (column, row, doubly)] == [
        "col",
        "row",
        "both",
    ]
