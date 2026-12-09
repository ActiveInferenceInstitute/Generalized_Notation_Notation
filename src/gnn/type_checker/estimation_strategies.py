"""
Pure computational strategies for estimating GNN resource requirements.

Scheduled for removal (core-021): it only re-exports
``gnn.type_checker.estimation.strategies``.
Importing it warns and it will be removed in the next minor release.
"""

# Re-export from the estimation subpackage.
import warnings
from typing import Any

from .estimation.strategies import (
    calculate_complexity,
    detailed_memory_breakdown,
    estimate_batched_inference,
    estimate_flops,
    estimate_inference,
    estimate_inference_time,
    estimate_matrix_operation_costs,
    estimate_memory,
    estimate_model_overhead,
    estimate_storage,
)

warnings.warn(
    f"{__name__} is scheduled for removal in the next minor release; "
    "import from gnn.type_checker.estimation.strategies",
    DeprecationWarning,
    stacklevel=2,
)

__all__: list[Any] = [
    "calculate_complexity",
    "detailed_memory_breakdown",
    "estimate_batched_inference",
    "estimate_flops",
    "estimate_inference",
    "estimate_inference_time",
    "estimate_matrix_operation_costs",
    "estimate_memory",
    "estimate_model_overhead",
    "estimate_storage",
]
