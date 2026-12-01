#!/usr/bin/env python3
"""
Pipeline module for centralized configuration and utilities.

Importing ``gnn.pipeline`` is light (PEP 562 lazy re-exports): the package
root loads only the step registry, the version and the default paths. The
configuration, execution and health-check names import their owning
submodule on first use, so a reader of run receipts
(``gnn.pipeline.receipt_schemas``) does not load PyYAML, psutil, pydantic or
NumPy through the package root.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from gnn.pipeline.step_registry import STEP_METADATA_DICT as STEP_METADATA

# Module metadata (single version source)
from ._version import __version__
from .defaults import DEFAULT_OUTPUT_DIR, DEFAULT_TARGET_DIR

if TYPE_CHECKING:
    # Static re-export surface for type checkers; resolved lazily at runtime.
    from .config import (
        PipelineConfig,
        StepConfig,
        get_output_dir_for_script,
        get_pipeline_config,
        set_pipeline_config,
    )
    from .execution import (
        StepExecutionResult,
        create_pipeline_config,
        execute_pipeline_step,
        execute_pipeline_steps,
        get_pipeline_info,
        get_pipeline_status,
        resolve_step_numbers,
        run_pipeline,
        validate_pipeline_config,
    )
    from .health_check import EnhancedHealthChecker, run_enhanced_health_check

#: Re-exported name -> owning submodule. Resolving a name imports only that
#: submodule.
_EXPORT_MAP: dict[str, str] = {
    "PipelineConfig": "config",
    "StepConfig": "config",
    "get_output_dir_for_script": "config",
    "get_pipeline_config": "config",
    "set_pipeline_config": "config",
    "StepExecutionResult": "execution",
    "create_pipeline_config": "execution",
    "execute_pipeline_step": "execution",
    "execute_pipeline_steps": "execution",
    "get_pipeline_info": "execution",
    "get_pipeline_status": "execution",
    "resolve_step_numbers": "execution",
    "run_pipeline": "execution",
    "validate_pipeline_config": "execution",
    "EnhancedHealthChecker": "health_check",
    "run_enhanced_health_check": "health_check",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve a re-exported name or a submodule (PEP 562).

    A re-exported name imports its owning submodule on first access and is
    cached in the module globals. Any other public name that is a submodule
    of this package imports that submodule, as ``gnn.pipeline.<submodule>``
    resolved when the package root imported its submodules eagerly. An
    ImportError raised while importing a submodule propagates unchanged.
    """
    from importlib import import_module

    module_name = _EXPORT_MAP.get(name)
    if module_name is not None:
        value = getattr(import_module(f".{module_name}", __name__), name)
        globals()[name] = value
        return value
    if not name.startswith("_"):
        from importlib.util import find_spec

        if find_spec(f"{__name__}.{name}") is not None:
            return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include the lazy re-exports in ``dir(gnn.pipeline)``."""
    return sorted(set(globals()) | set(_EXPORT_MAP))


def _export(name: str) -> Any:
    """Return a re-export, honoring a value already bound on this module."""
    return globals()[name] if name in globals() else __getattr__(name)


__author__ = "Active Inference Institute"
__description__ = "GNN pipeline orchestration and execution"

# Feature availability flags
FEATURES: dict[str, Any] = {
    "pipeline_orchestration": True,
    "step_execution": True,
    "configuration_management": True,
    "performance_monitoring": True,
    "error_handling": True,
    "dependency_validation": True,
}


class PipelineOrchestrator:
    """Small programmatic adapter over the real ``main.py`` orchestrator."""

    def __init__(
        self,
        target_dir: str = DEFAULT_TARGET_DIR,
        output_dir: str = DEFAULT_OUTPUT_DIR,
        steps: list[str] | str | None = "all",
        verbose: bool = False,
    ) -> None:
        """Initialize the instance."""
        self.target_dir = target_dir
        self.output_dir = output_dir
        self.steps = steps
        self.verbose = verbose

    def run(self) -> bool:
        """Execute configured steps through ``pipeline.execution.run_pipeline``."""
        result = _export("run_pipeline")(
            target_dir=self.target_dir,
            output_dir=self.output_dir,
            steps=self.steps,
            verbose=self.verbose,
        )
        return bool(result.get("success"))

    def get_pipeline_steps(self) -> list[str]:
        """Return pipeline steps."""
        cfg = _export("get_pipeline_config")()
        steps = cfg.get("steps") if isinstance(cfg, dict) else None
        if steps is None:
            steps = list(STEP_METADATA.keys())
        return list(steps)

    def execute_pipeline(self, pipeline_data: dict | None = None) -> dict:
        """Execute the caller's options with this instance's settings as defaults."""
        data = pipeline_data or {}
        default_steps = None if "steps" in data or "only_steps" in data else self.steps
        default_verbose = None if "verbose" in data else self.verbose
        result: dict[str, Any] = _export("run_pipeline")(
            pipeline_data=data,
            target_dir=data.get("target_dir")
            or data.get("input_dir")
            or data.get("temp_dir")
            or self.target_dir,
            output_dir=data.get("output_dir") or self.output_dir,
            steps=default_steps,
            verbose=default_verbose,
        )
        result.setdefault("status", "SUCCESS" if result.get("success") else "FAILED")
        result.setdefault("executed", len(result.get("steps_executed", [])))
        return result


class PipelineStep:
    """Programmatic adapter for executing one registered pipeline step."""

    def __init__(
        self,
        name: str,
        target_dir: str = DEFAULT_TARGET_DIR,
        output_dir: str = DEFAULT_OUTPUT_DIR,
        verbose: bool = False,
    ) -> None:
        """Initialize the instance."""
        self.name = name
        self.target_dir = target_dir
        self.output_dir = output_dir
        self.verbose = verbose

    def execute(self) -> bool:
        """Execute this step through the same subprocess path used by ``main.py``."""
        result = _export("execute_pipeline_step")(
            self.name,
            {"verbose": self.verbose},
            {"target_dir": self.target_dir, "output_dir": self.output_dir},
        )
        return bool(result.success)

    def validate(self) -> bool:
        """Return whether this step name resolves to the registered step metadata."""
        return validate_pipeline_step(self.name) or any(
            self.name == key.split("_", 1)[-1] for key in STEP_METADATA
        )


def get_module_info() -> dict:
    """Return pipeline module metadata for composability and MCP discovery."""
    return {
        "version": __version__,
        "description": "GNN pipeline orchestration and execution",
        "features": FEATURES,
        "pipeline_steps": list(STEP_METADATA.keys()),
        "author": "Active Inference Institute",
    }


def validate_pipeline_step(step_name: str) -> bool:
    """Validate that a pipeline step configuration is well-formed."""
    return step_name in STEP_METADATA


def discover_pipeline_steps() -> list[str]:
    """Discover all available pipeline step modules in the src directory."""
    return list(STEP_METADATA.keys())


# Main API functions
__all__: list[str] = [
    # Configuration
    "get_pipeline_config",
    "set_pipeline_config",
    "PipelineConfig",
    "StepConfig",
    "STEP_METADATA",
    "get_output_dir_for_script",
    "DEFAULT_TARGET_DIR",
    "DEFAULT_OUTPUT_DIR",
    # Health Check
    "run_enhanced_health_check",
    "EnhancedHealthChecker",
    # Execution
    "run_pipeline",
    "get_pipeline_status",
    "validate_pipeline_config",
    "get_pipeline_info",
    "create_pipeline_config",
    "execute_pipeline_step",
    "execute_pipeline_steps",
    "StepExecutionResult",
    "resolve_step_numbers",
    "PipelineOrchestrator",
    "PipelineStep",
    # Metadata
    "FEATURES",
    "__version__",
    "get_module_info",
    "validate_pipeline_step",
    "discover_pipeline_steps",
]
