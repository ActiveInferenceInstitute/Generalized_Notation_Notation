"""Earlier import path of :mod:`gnn.pipeline.step_prerequisites`.

The pre-execution prerequisite checks read the step registry, so they live in
``gnn.pipeline``. This module re-exports the same functions because
``src/gnn/main.py``, an FEP custody contract file, imports this path and
``gnn.utils`` exports ``validate_step_prerequisites`` and
``validate_pipeline_step_sequence`` from it. New code imports
``gnn.pipeline.step_prerequisites``.

It holds no logic and is the only kind of module in the core layer allowed
to import ``gnn.pipeline``: ``tests/architecture/core_layers.py`` lists it
in a frozen allowlist that may only shrink.
"""

from gnn.pipeline.step_prerequisites import (
    check_pipeline_readiness,
    validate_pipeline_step_sequence,
    validate_step_outputs,
    validate_step_prerequisites,
)

__all__ = [
    "check_pipeline_readiness",
    "validate_pipeline_step_sequence",
    "validate_step_outputs",
    "validate_step_prerequisites",
]
