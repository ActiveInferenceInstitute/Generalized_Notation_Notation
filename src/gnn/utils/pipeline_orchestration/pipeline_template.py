"""Earlier import path of :mod:`gnn.pipeline.step_script`.

``create_standardized_pipeline_script`` resolves each step's output directory
from the pipeline step registry, so it lives in ``gnn.pipeline``. This module
re-exports the same public names because ``gnn.utils`` exports
``create_standardized_pipeline_script`` from it and the path is documented.
Numbered step scripts and new code import ``gnn.pipeline.step_script``.

It holds no logic and is the only kind of module in the core layer allowed
to import ``gnn.pipeline``: ``tests/architecture/core_layers.py`` lists it
in a frozen allowlist that may only shrink.
"""

from gnn.pipeline.step_script import (
    UTILS_AVAILABLE,
    coerce_step_exit_code,
    create_standardized_pipeline_script,
    log_step_error,
    log_step_start,
    log_step_success,
    log_step_warning,
    setup_step_logging,
)

__all__ = [
    "UTILS_AVAILABLE",
    "coerce_step_exit_code",
    "create_standardized_pipeline_script",
    "log_step_error",
    "log_step_start",
    "log_step_success",
    "log_step_warning",
    "setup_step_logging",
]
