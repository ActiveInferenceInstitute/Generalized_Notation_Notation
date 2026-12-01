#!/usr/bin/env python3
"""Uniform subprocess execution envelope for GNN execution backends.

The envelope (``run_subprocess_envelope``), its sentinel exit codes and the
cancellation token live in :mod:`gnn.utils.runtime_safety.subprocess_envelope`,
so the framework probes in ``gnn.utils`` share the same supervision without
importing ``gnn.execute``. This module re-exports the same objects; every
``from gnn.execute.subprocess_envelope import ...`` keeps working and
``isinstance`` checks agree across both paths. Tests that patch the envelope's
internals patch the owning module.
"""

from __future__ import annotations

from gnn.utils.runtime_safety.subprocess_envelope import (
    DEFAULT_TIMEOUT_SECONDS,
    INTERNAL_ERROR,
    NEVER_STARTED,
    UNKNOWN_STATE,
    CancelToken,
    run_subprocess_envelope,
)
from gnn.utils.runtime_safety.subprocess_envelope import (
    _resolve_timeout as _resolve_timeout,
)

__all__ = [
    "run_subprocess_envelope",
    "CancelToken",
    "DEFAULT_TIMEOUT_SECONDS",
    "NEVER_STARTED",
    "INTERNAL_ERROR",
    "UNKNOWN_STATE",
]
