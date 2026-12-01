"""Pipeline-orchestration concern package (S2-33 Step 3): canonical home of
the ``pipeline_monitor``/``pipeline_dependencies``/``base_processor``/
``execution_utils`` leaves that used to live in the ``gnn/utils`` top-level
grab-bag, plus the earlier import paths of the registry-bound helpers that
moved to ``gnn.pipeline``.

Re-exports the core leaves' public names as real objects (not lazy — design
§4.3.1). Import-weight note (I1): this package is NOT imported by
``import gnn.utils`` — the top-level facade stays lazy through its PEP 562
map (guarded by tests/tests/test_light_import.py). Importing this package
eagerly imports every core leaf, which is the same cost the old
``import gnn.utils.pipeline_monitor`` paid.

The package is deliberately NOT named ``pipeline/`` (risk R1: top-level
``gnn.pipeline`` already exists).

Leaf inventory:
- pipeline_monitor: ``PipelineMonitor``/``Alert``/``PipelineHealth`` and the
  health-report entry points (the ``pipeline_monitor`` module-level singleton
  instance is intentionally NOT re-exported here: binding it as a package
  attribute would shadow the ``pipeline_monitor`` submodule for
  ``from ... import pipeline_monitor`` module-object imports — I6 guard)
- pipeline_dependencies: ``PipelineDependencyManager`` and dependency probes
- base_processor: ``BaseProcessor``/``ProcessingResult``/``create_processor``
- execution_utils: ``execute_command_streaming``

Upward aliases (the implementations read the pipeline step registry, so
they live in ``gnn.pipeline``; each alias module only re-exports):
- pipeline_validator -> ``gnn.pipeline.step_prerequisites``
  (pre-execution prerequisite/step-sequence validation)
- pipeline_template -> ``gnn.pipeline.step_script``
  (``create_standardized_pipeline_script``)
- pipeline_step_dependencies -> ``gnn.pipeline.step_dependencies``
  (step/script dependency tables and resolvers)

This package resolves the aliased names on first access (``__getattr__``), so
importing it, or any of its leaves, never loads ``gnn.pipeline``. The alias
modules are the frozen allowlist in ``tests/architecture/core_layers.py``.

Cross-family imports go through leaf modules, never through any facade (I5).
The old top-level paths (``gnn/utils/pipeline_monitor.py`` etc.) were removed
with the SC-38 facade takedown; ``gnn/utils/pipeline.py`` remains the
self-declared compat entry and now delegates its argument imports here.
"""

from typing import Any

from gnn.utils.pipeline_orchestration.base_processor import (
    BaseProcessor,
    ProcessingResult,
    create_processor,
)
from gnn.utils.pipeline_orchestration.execution_utils import (
    execute_command_streaming,
)
from gnn.utils.pipeline_orchestration.pipeline_dependencies import (
    DependencyResult,
    PipelineDependencyManager,
    StepDependencyInfo,
    get_pipeline_dependency_manager,
)
from gnn.utils.pipeline_orchestration.pipeline_monitor import (
    Alert,
    AlertLevel,
    HealthStatus,
    PipelineHealth,
    PipelineMonitor,
    StepMetrics,
    generate_pipeline_health_report,
    get_pipeline_health_status,
    record_step_execution,
    start_pipeline_monitoring,
    stop_pipeline_monitoring,
)

#: Names re-exported through the upward alias modules, resolved on first
#: access so importing this package never loads ``gnn.pipeline``.
_PIPELINE_ALIASES: dict[str, str] = {
    "PIPELINE_SCRIPT_STEPS": "pipeline_step_dependencies",
    "PIPELINE_STEP_DEPENDENCIES": "pipeline_step_dependencies",
    "PIPELINE_STEP_SCRIPTS": "pipeline_step_dependencies",
    "dependency_scripts_for_script": "pipeline_step_dependencies",
    "dependency_steps_for_step": "pipeline_step_dependencies",
    "normalize_script_name": "pipeline_step_dependencies",
    "resolve_step_dependencies": "pipeline_step_dependencies",
    "step_number_for_script": "pipeline_step_dependencies",
    "UTILS_AVAILABLE": "pipeline_template",
    "create_standardized_pipeline_script": "pipeline_template",
    "check_pipeline_readiness": "pipeline_validator",
    "validate_pipeline_step_sequence": "pipeline_validator",
    "validate_step_outputs": "pipeline_validator",
    "validate_step_prerequisites": "pipeline_validator",
}


def __getattr__(name: str) -> Any:
    """Resolve a name re-exported by an upward alias module (PEP 562)."""
    module_name = _PIPELINE_ALIASES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_PIPELINE_ALIASES))


__all__: list[str] = [
    "Alert",
    "AlertLevel",
    "BaseProcessor",
    "DependencyResult",
    "HealthStatus",
    "PIPELINE_SCRIPT_STEPS",
    "PIPELINE_STEP_DEPENDENCIES",
    "PIPELINE_STEP_SCRIPTS",
    "PipelineDependencyManager",
    "PipelineHealth",
    "PipelineMonitor",
    "ProcessingResult",
    "StepDependencyInfo",
    "StepMetrics",
    "UTILS_AVAILABLE",
    "check_pipeline_readiness",
    "create_processor",
    "create_standardized_pipeline_script",
    "dependency_scripts_for_script",
    "dependency_steps_for_step",
    "execute_command_streaming",
    "generate_pipeline_health_report",
    "get_pipeline_dependency_manager",
    "get_pipeline_health_status",
    "normalize_script_name",
    "record_step_execution",
    "resolve_step_dependencies",
    "start_pipeline_monitoring",
    "step_number_for_script",
    "stop_pipeline_monitoring",
    "validate_pipeline_step_sequence",
    "validate_step_outputs",
    "validate_step_prerequisites",
]
