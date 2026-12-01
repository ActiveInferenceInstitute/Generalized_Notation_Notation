"""
Testing module for GNN

This module contains test files and performance benchmarks.
"""

from typing import Any

from .round_trip_strategy import RoundTripTestStrategy

__all__: list[Any] = ["RoundTripTestStrategy", "create_round_trip_tester"]


def create_round_trip_tester() -> Any:
    """Build the round-trip tester for ``GNNValidator`` round-trip validation.

    Pass this function as ``round_trip_tester_factory``:
    ``GNNValidator(enable_round_trip_testing=True,
    round_trip_tester_factory=create_round_trip_tester)``. The schema
    validator sits in the reader core and never imports this package; it calls
    the factory under its own failure handling, so importing the tester here,
    lazily, keeps that handling unchanged.
    """
    from .round_trip_tester import GNNRoundTripTester

    return GNNRoundTripTester()
