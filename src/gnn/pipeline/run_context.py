"""Immutable, byte-bound model selection shared by every pipeline executor.

The input view copies exact source bytes into a private per-step directory.
This supports shallow standalone consumers without widening a matrix selection or
changing scientific input. Original paths and hashes remain in the manifest.

The snapshot types and the :func:`current_run_context` accessor live in the
standard-library leaf :mod:`gnn.utils.runtime_safety.run_context`, so that
``gnn.utils`` and the type checker can read the invocation deadline without
importing this package; this module re-exports the same objects and owns run
planning and source discovery.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Iterable

from gnn.utils.runtime_safety.run_context import (
    CONTEXT_ENV,
    ModelRef,
    RunContext,
    _source_bytes,
    current_run_context,
)

__all__ = [
    "CONTEXT_ENV",
    "ModelRef",
    "RunContext",
    "build_run_context",
    "current_run_context",
    "effective_input_config",
    "model_provenance",
    "selected_model_sources",
]


def build_run_context(
    target_dir: Path,
    output_dir: Path,
    run_id: str,
    selected_steps: Iterable[int],
    config: dict[str, Any],
    *,
    frameworks: Iterable[str] = (),
    recursive: bool = True,
    comprehensive: bool = False,
) -> RunContext:
    """Resolve source discovery and matrix selection once at invocation startup."""
    from gnn.parsers.common import get_supported_gnn_extensions
    from gnn.pipeline.step_registry import STEPS
    from gnn.processing.discovery import is_model_source_path

    started = time.monotonic()
    timeout = (config.get("pipeline") or {}).get("timeout", {}).get("total")
    deadline = None
    if timeout is not None:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("pipeline.timeout.total must be a positive number or null")
        deadline = started + float(timeout)
    root = target_dir.resolve()
    extensions = set(get_supported_gnn_extensions())
    if not root.is_dir():
        raise ValueError(f"Pipeline input must be a directory: {root}")
    discovered = root.rglob("*") if recursive else root.glob("*")
    candidates = sorted(
        p for p in discovered if p.is_file() and p.suffix.lower() in extensions
    )
    files = []
    exclusions = (
        []
        if recursive
        else [
            (path.relative_to(root).as_posix(), "non_recursive_directory")
            for path in sorted(root.iterdir())
            if path.is_dir()
        ]
    )
    for source in candidates:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Pipeline total deadline expired")
        relative_source = source.relative_to(root)
        reason = (
            "documentation"
            if not is_model_source_path(source)
            else "archived"
            if "archived_gnn_files" in relative_source.parts
            else None
        )
        if reason:
            exclusions.append((relative_source.as_posix(), reason))
        elif not source.resolve().is_relative_to(root):
            raise ValueError(f"Model source escapes input root: {relative_source}")
        else:
            files.append(source)
    steps = tuple(sorted(set(selected_steps)))
    matrix = config.get("testing_matrix") or {}
    folder_rules = matrix.get("folders") or {}
    defaults = tuple(matrix.get("default_steps") or ())
    scopes = {
        int(step.script_stem.split("_")[0]): step.execution_scope for step in STEPS
    }
    stems: dict[str, int] = {}
    for source in files:
        stems[source.stem] = stems.get(source.stem, 0) + 1
    models = []
    for source in files:
        relative = source.relative_to(root).as_posix()
        digest = hashlib.sha256(relative.encode()).hexdigest()[:12]
        model_id = f"{re.sub(r'[^A-Za-z0-9_-]', '_', source.stem)}-{digest}"
        allowed = steps
        if matrix.get("enabled") and len(source.relative_to(root).parts) > 1:
            configured = folder_rules.get(source.relative_to(root).parts[0], defaults)
            # Environment and run-wide consumers do not acquire folder routing.
            allowed = tuple(
                step
                for step in steps
                if step in configured or scopes[step] == "run" or step in {0, 13, 22}
            )
            if allowed and all(scopes[step] == "run" for step in allowed):
                allowed = ()
                exclusions.append((relative, "matrix_selection"))
        models.append(
            ModelRef(
                str(source),
                relative,
                model_id,
                hashlib.sha256(_source_bytes(source, deadline)).hexdigest(),
                source.stem if stems[source.stem] == 1 else model_id,
                allowed,
            )
        )
    if timeout is None:
        from gnn.pipeline.step_timeouts import resolve_step_timeout

        # Same resolution as dispatch (summary_wiring), so a step's configured
        # budget (GNN_STEP_TIMEOUT_{N}, llm.timeout_seconds, comprehensive)
        # is not clamped by a run total computed from different numbers.
        llm_models = sum(13 in model.steps for model in models)
        budgets = {
            int(step.script_stem.split("_")[0]): resolve_step_timeout(
                f"{step.script_stem}.py",
                comprehensive=comprehensive,
                input_config=config,
                llm_model_count=llm_models,
            )
            for step in STEPS
        }
        deadline = started + sum(budgets[step] for step in steps)
    return RunContext(
        run_id,
        str(root),
        str(output_dir.resolve()),
        json.dumps(config, sort_keys=True, default=str),
        tuple(frameworks),
        steps,
        tuple(models),
        deadline,
        tuple(exclusions),
    )


def model_provenance(path: Path, step_number: int) -> dict[str, str]:
    """Bind a staged source or artifact path to its original selected model."""
    context = current_run_context()
    if context is None:
        return {}
    for model in context.selected_models(step_number):
        if (
            path.resolve() == Path(model.source_path).resolve()
            or path.stem == model.artifact_stem
            or model.artifact_stem in path.parts
        ):
            return {
                "model_id": model.model_id,
                "source_path": model.source_path,
                "source_relative_path": model.relative_path,
                "source_sha256": model.sha256,
            }
    return {}


def effective_input_config() -> dict[str, Any] | None:
    """Return the top-level configuration snapshot for child processors."""
    context = current_run_context()
    return context.input_config if context else None


def selected_model_sources(
    target_dir: Path,
    step_number: int,
    *,
    recursive: bool = True,
    extensions: Iterable[str] | None = None,
) -> list[Path]:
    """Discover standalone inputs or project the current immutable selection."""
    from gnn.processing.discovery import is_model_source_path

    context = current_run_context()
    suffixes = set(extensions or (".md",))
    if context:
        view = context.input_view(step_number)
        return [
            view / f"{model.artifact_stem}{Path(model.source_path).suffix}"
            for model in context.selected_models(step_number)
            if Path(model.source_path).suffix.lower() in suffixes
        ]
    candidates = target_dir.rglob("*") if recursive else target_dir.glob("*")
    return sorted(
        p
        for p in candidates
        if p.is_file()
        and p.suffix.lower() in suffixes
        and is_model_source_path(p)
        and "archived_gnn_files" not in p.parts
    )
