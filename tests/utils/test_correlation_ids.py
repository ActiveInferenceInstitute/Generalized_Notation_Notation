"""Correlation IDs must be unique even when created within the same second."""

from __future__ import annotations

import re

from gnn.utils.errors.error_handling import generate_correlation_id
from gnn.utils.observability.structured_logging import StructuredLogger


def test_correlation_ids_are_unique_within_one_second() -> None:
    ids = {generate_correlation_id() for _ in range(1000)}
    assert len(ids) == 1000


def test_correlation_id_format_is_prefix_timestamp_hex() -> None:
    assert re.fullmatch(r"step_\d+_[0-9a-f]{8}", generate_correlation_id("step"))


def test_structured_logger_uses_the_shared_generator() -> None:
    first = StructuredLogger("gnn.test.correlation.a").correlation_id
    second = StructuredLogger("gnn.test.correlation.b").correlation_id
    assert re.fullmatch(r"gnn_\d+_[0-9a-f]{8}", first)
    assert first != second
