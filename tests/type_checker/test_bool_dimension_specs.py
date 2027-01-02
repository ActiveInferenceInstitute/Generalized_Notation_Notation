"""Boolean axes must not be read as integer sizes.

``bool`` is a subclass of ``int``, so a JSON ``true`` used to count as size 1
and ``{"A": [3, True], "s": [1]}`` was reported compatible.
"""

from __future__ import annotations

from gnn.type_checker.checking.dimensions import validate_dimension_compatibility


def test_bool_axis_is_not_a_size_of_one() -> None:
    result = validate_dimension_compatibility({"A": [3, True], "s": [1]})
    assert "A" not in result["variables_checked"]
    assert "A" not in result["dimension_map"]
    assert result["dimension_map"]["s"] == [1]
    assert result["issues"] == []

    as_tuple = validate_dimension_compatibility({"A": (3, True), "s": (1,)})
    assert "A" not in as_tuple["variables_checked"]


def test_integer_state_axis_is_still_checked() -> None:
    matched = validate_dimension_compatibility({"A": [3, 1], "s": [1]})
    assert set(matched["variables_checked"]) == {"A", "s"}
    assert matched["issues"] == []

    mismatched = validate_dimension_compatibility({"A": [3, 2], "s": [1]})
    assert any("hidden states" in issue for issue in mismatched["issues"])
