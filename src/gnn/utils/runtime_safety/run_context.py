"""Immutable, byte-bound run-context snapshot and its accessor.

:class:`RunContext` is the resolved invocation configuration, the selected
model sources (:class:`ModelRef`, bound to their exact bytes) and the absolute
deadline that every pipeline executor shares. :func:`current_run_context`
reads the snapshot named by ``GNN_RUN_CONTEXT_FILE`` and verifies it against
``GNN_RUN_ID``; standalone calls (no snapshot) get ``None``.

The snapshot and its accessor live in this leaf, which imports only the
standard library and its own concern package, so that ``gnn.utils`` modules
(the streaming worker supervisor, framework probes) and the type checker can
honour the invocation deadline without importing ``gnn.pipeline``.
``gnn.pipeline.run_context`` re-exports the same objects and owns planning
(:func:`~gnn.pipeline.run_context.build_run_context`) and source discovery.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gnn.utils.runtime_safety.atomic_files import atomic_write_text
from gnn.utils.runtime_safety.matrix_file import (
    MATRIX_FILE_MAX_ELEMENTS,
    find_matrix_files,
)

__all__ = [
    "CONTEXT_ENV",
    "ModelRef",
    "RunContext",
    "current_run_context",
]

CONTEXT_ENV = "GNN_RUN_CONTEXT_FILE"


def _source_bytes(path: Path, deadline: float | None) -> bytes:
    """Read a source with deadline checks between bounded chunks."""
    chunks = []
    with path.open("rb") as stream:
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Pipeline total deadline expired")
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
    data = b"".join(chunks)
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Pipeline total deadline expired")
    return data


@dataclass(frozen=True)
class ModelRef:
    """Original source identity and collision-safe artifact stem."""

    source_path: str
    relative_path: str
    model_id: str
    sha256: str
    artifact_stem: str
    steps: tuple[int, ...]


@dataclass(frozen=True)
class RunContext:
    """Resolved invocation configuration, selected inputs, and absolute deadline."""

    run_id: str
    input_root: str
    output_root: str
    config_json: str
    frameworks: tuple[str, ...]
    selected_steps: tuple[int, ...]
    models: tuple[ModelRef, ...]
    deadline_monotonic: float | None = None
    exclusions: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", self.run_id):
            raise ValueError("run_id must be a filesystem-safe invocation identifier")
        if self.deadline_monotonic is not None and (
            isinstance(self.deadline_monotonic, bool)
            or not isinstance(self.deadline_monotonic, (int, float))
            or not math.isfinite(self.deadline_monotonic)
        ):
            raise ValueError("Run deadline must be finite")
        if len({model.model_id for model in self.models}) != len(self.models):
            raise ValueError("Duplicate model identities in run context")
        if len({model.artifact_stem for model in self.models}) != len(self.models):
            raise ValueError("Duplicate artifact stems in run context")
        for model in self.models:
            relative = Path(model.relative_path)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid model relative path")
            if Path(model.artifact_stem).name != model.artifact_stem:
                raise ValueError("Invalid artifact stem")
            if (
                Path(model.source_path).resolve()
                != (Path(self.input_root) / relative).resolve()
            ):
                raise ValueError(
                    "Model source does not match its original relative path"
                )
            if (
                not Path(model.source_path)
                .resolve()
                .is_relative_to(Path(self.input_root).resolve())
            ):
                raise ValueError("Model source escapes input root")

    @property
    def input_config(self) -> dict[str, Any]:
        """Return a fresh configuration copy; callers cannot mutate the snapshot."""
        return dict(json.loads(self.config_json))

    def selected_models(self, step_number: int) -> tuple[ModelRef, ...]:
        """Return the exact model set authorized for a step."""
        return tuple(model for model in self.models if step_number in model.steps)

    def remaining_seconds(self) -> float | None:
        """Return remaining monotonic wall-clock budget, or None when unbounded."""
        if self.deadline_monotonic is None:
            return None
        return max(0.0, self.deadline_monotonic - time.monotonic())

    def bounded_timeout(self, seconds: float) -> float:
        """Intersect a local budget with the invocation deadline."""
        remaining = self.remaining_seconds()
        return seconds if remaining is None else min(seconds, remaining)

    def process_deadlines(
        self, local_timeout: float | None, cleanup_seconds: float = 1.0
    ) -> tuple[float | None, float, float | None]:
        """Reserve supervised cleanup inside this invocation's absolute budget."""
        from gnn.utils.runtime_safety.process_budget import resolve_process_deadlines

        return resolve_process_deadlines(
            local_timeout,
            deadline_monotonic=self.deadline_monotonic,
            cleanup_seconds=cleanup_seconds,
        )

    def verify_sources(self) -> None:
        """Fail closed when the original source set changes after planning."""
        for model in self.models:
            self.raise_if_expired()
            if (
                hashlib.sha256(
                    _source_bytes(Path(model.source_path), self.deadline_monotonic)
                ).hexdigest()
                != model.sha256
            ):
                raise ValueError(
                    f"Model source changed after run planning: {model.relative_path}"
                )

    def raise_if_expired(self) -> None:
        """Stop planning, copying, and finalization work after the shared deadline."""
        if self.remaining_seconds() == 0:
            raise TimeoutError("Pipeline total deadline expired")

    def write(self, path: Path) -> Path:
        """Save the immutable snapshot atomically."""
        atomic_write_text(path, json.dumps(asdict(self), indent=2))
        return path

    @classmethod
    def read(cls, path: Path) -> RunContext:
        """Read and validate an invocation snapshot."""
        value = json.loads(path.read_text(encoding="utf-8"))
        value["models"] = tuple(
            ModelRef(**{**model, "steps": tuple(model["steps"])})
            for model in value["models"]
        )
        value["frameworks"] = tuple(value["frameworks"])
        value["selected_steps"] = tuple(value["selected_steps"])
        value["exclusions"] = tuple(
            tuple(record) for record in value.get("exclusions", ())
        )
        context = cls(**value)
        if len({m.model_id for m in context.models}) != len(context.models):
            raise ValueError("Duplicate model identities in run context")
        return context

    @staticmethod
    def _matrix_files(models: tuple[ModelRef, ...]) -> dict[str, Path]:
        """Collect the ``@file(...)`` tables of ``models`` by view-relative name.

        The bytes are not checked here: each reference carries its SHA-256
        inside the already bound model source, and reading the table checks it.
        """
        tables: dict[str, Path] = {}
        for model in models:
            source = Path(model.source_path)
            if source.suffix != ".md":
                continue
            content = source.read_text(encoding="utf-8", errors="replace")
            for name, table in find_matrix_files(content, source.parent).items():
                if table.stat().st_size > MATRIX_FILE_MAX_ELEMENTS * 8 + 64 * 1024:
                    continue
                known = tables.setdefault(name, table)
                if known != table and known.read_bytes() != table.read_bytes():
                    raise ValueError(
                        f"Two selected models use different tables named {name!r}; "
                        "give each model's tables their own names"
                    )
        return tables

    def input_view(self, step_number: int) -> Path:
        """Materialize verified bytes for one step, preserving a fixed selection."""
        selected = self.selected_models(step_number)
        fingerprint = hashlib.sha256(
            json.dumps([asdict(model) for model in selected], sort_keys=True).encode()
        ).hexdigest()[:24]
        view = (
            Path(self.output_root)
            / "00_pipeline_summary"
            / "selection"
            / self.run_id
            / fingerprint
            / str(step_number)
        )
        view.mkdir(parents=True, exist_ok=True)
        expected = {
            f"{model.artifact_stem}{Path(model.source_path).suffix}"
            for model in selected
        }
        tables = self._matrix_files(selected)
        allowed = expected | set(tables)
        if any(
            path.is_symlink()
            or (path.is_file() and path.relative_to(view).as_posix() not in allowed)
            for path in view.rglob("*")
        ):
            raise ValueError("Unexpected file in immutable model input view")
        for name, table in tables.items():
            self.raise_if_expired()
            destination = view / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(_source_bytes(table, self.deadline_monotonic))
        for model in selected:
            self.raise_if_expired()
            source = Path(model.source_path)
            data = _source_bytes(source, self.deadline_monotonic)
            if hashlib.sha256(data).hexdigest() != model.sha256:
                raise ValueError(
                    f"Model source changed after run planning: {model.relative_path}"
                )
            destination = view / f"{model.artifact_stem}{source.suffix}"
            # No generated model text: this is an exact copy of the bound bytes.
            destination.write_bytes(data)
        return view


def current_run_context() -> RunContext | None:
    """Read the explicit run context; standalone calls retain their own discovery."""
    path = os.environ.get(CONTEXT_ENV)
    if not path:
        return None
    context = RunContext.read(Path(path))
    if context.run_id != os.environ.get("GNN_RUN_ID"):
        raise ValueError("Run context identity does not match GNN_RUN_ID")
    return context
