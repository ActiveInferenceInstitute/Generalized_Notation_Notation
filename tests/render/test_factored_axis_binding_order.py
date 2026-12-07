"""Factored A axes bind in written connection order whatever the sizes (core-037)."""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn.render.pomdp_processor import POMDPRenderProcessor


def _factors(size_f0: int, size_f1: int) -> list[dict[str, object]]:
    return [{"name": "s_f0", "size": size_f0}, {"name": "s_f1", "size": size_f1}]


@pytest.mark.parametrize(
    ("size_f0", "size_f1"),
    [(2, 3), (3, 3)],
    ids=["unequal", "equal"],
)
def test_written_order_binds_axes(tmp_path: Path, size_f0: int, size_f1: int) -> None:
    processor = POMDPRenderProcessor(tmp_path)
    # ``(s_f1, s_f0) > A_m0`` with A's state axes written in that order.
    indices = processor._match_state_indices_for_matrix(
        "A_m0",
        _factors(size_f0, size_f1),
        (size_f1, size_f0),
        linked=("s_f1", "s_f0"),
    )
    assert indices == [1, 0]


def test_declaration_order_when_written_order_does_not_fit(tmp_path: Path) -> None:
    processor = POMDPRenderProcessor(tmp_path)
    indices = processor._match_state_indices_for_matrix(
        "A_m0", _factors(2, 3), (2, 3), linked=("s_f1", "s_f0")
    )
    assert indices == [0, 1]
