"""Earlier import path of :mod:`gnn.pipeline.step_dependencies`.

The step dependency tables derive from the pipeline step registry, so they live
in ``gnn.pipeline``. This module re-exports the same objects because
``src/gnn/main.py``, an FEP custody contract file, imports this path. New code
imports ``gnn.pipeline.step_dependencies``.

It holds no logic and is the only kind of module in the core layer allowed
to import ``gnn.pipeline``: ``tests/architecture/core_layers.py`` lists it
in a frozen allowlist that may only shrink.
"""

from gnn.pipeline.step_dependencies import (
    PIPELINE_OPTIONAL_PRODUCERS,
    PIPELINE_SCRIPT_STEPS,
    PIPELINE_STEP_DEPENDENCIES,
    PIPELINE_STEP_SCRIPTS,
    dependency_scripts_for_script,
    dependency_steps_for_step,
    normalize_script_name,
    resolve_step_dependencies,
    step_number_for_script,
)

__all__ = [
    "PIPELINE_OPTIONAL_PRODUCERS",
    "PIPELINE_SCRIPT_STEPS",
    "PIPELINE_STEP_DEPENDENCIES",
    "PIPELINE_STEP_SCRIPTS",
    "dependency_scripts_for_script",
    "dependency_steps_for_step",
    "normalize_script_name",
    "resolve_step_dependencies",
    "step_number_for_script",
]
