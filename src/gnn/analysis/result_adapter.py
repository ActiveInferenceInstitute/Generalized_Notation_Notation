"""Compatibility facade re-exporting validated execution result views.

The implementation lives in :mod:`gnn.execute.result_adapter` so Step 12
(``gnn.execute``) does not import upward into Step 16 (``gnn.analysis``).
Every public symbol here is the exact same object.
"""

from __future__ import annotations

from gnn.execute.result_adapter import (
    categorical_trace,
    continuous_result_metrics,
    model_family,
    numeric_trace,
    result_views,
    stan_transition_view,
    structured_result_data,
)

__all__ = [
    "categorical_trace",
    "continuous_result_metrics",
    "model_family",
    "numeric_trace",
    "result_views",
    "stan_transition_view",
    "structured_result_data",
]
