"""The synchronous script-execution deadline scope.

``gnn.execute.preconditions.script_execution_scope`` sets this context variable
for the duration of one script's readiness, dispatch and cleanup; nested
probes and the subprocess envelope read it through
:func:`current_script_deadline` and never outlive it. The variable lives in
this standard-library leaf so that the envelope and the framework probes in
``gnn.utils`` can honour the scope without importing ``gnn.execute``;
``gnn.execute.preconditions`` re-exports the same objects.
"""

from __future__ import annotations

from contextvars import ContextVar

__all__ = ["current_script_deadline"]

_SCRIPT_DEADLINE: ContextVar[float | None] = ContextVar(
    "gnn_script_deadline", default=None
)


def current_script_deadline() -> float | None:
    """Return the ceiling of this thread's synchronous execution scope."""
    return _SCRIPT_DEADLINE.get()
