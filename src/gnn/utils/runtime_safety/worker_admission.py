"""Bounded worker-limit admission shared by configuration and execution.

:func:`validate_worker_count` admits a ``file_workers``/``step_workers``
value without numeric or Boolean coercion. Argument parsing and the YAML
configuration loader in ``gnn.utils`` use it, and so do the pipeline's public
execution surfaces. It lives in this standard-library-only leaf so that
``gnn.utils`` never imports ``gnn.pipeline``; ``gnn.pipeline.admission``
re-exports the same function objects. :func:`validate_boolean` (strict
Boolean flags) lives here for the same reason.
"""

from __future__ import annotations

from typing import Any

__all__ = ["validate_boolean", "validate_worker_count"]


def validate_worker_count(
    value: Any, *, field_name: str, allow_none: bool = False
) -> int | None:
    """Admit a bounded worker limit without numeric or Boolean coercion."""
    if value is None and allow_none:
        return None
    if type(value) is not int or not 1 <= value <= 256:
        raise ValueError(f"{field_name} must be an integer between 1 and 256")
    return value


def validate_boolean(value: Any, *, field_name: str) -> bool:
    """Reject implicit coercion of strings, numbers and containers into flags."""
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean")
    return value
