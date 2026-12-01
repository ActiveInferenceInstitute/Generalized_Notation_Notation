"""Opt-in sandbox for rendered-script execution (Step 12).

The ``GNN_SANDBOX`` policy (``off``, ``prefer``, ``require``), backend
detection and command wrapping live in :mod:`gnn.utils.runtime_safety.sandbox`,
next to the subprocess envelope that applies them. This module re-exports the
same objects, so every ``from gnn.execute.sandbox import ...`` keeps working.
Tests that patch backend detection patch the owning module.
"""

from __future__ import annotations

from gnn.utils.runtime_safety.sandbox import (
    SANDBOX_MODES,
    SandboxSpec,
    detect_sandbox,
    run_sandboxed,
    wrap_command,
)
from gnn.utils.runtime_safety.sandbox import (
    SandboxAdmission as SandboxAdmission,
)
from gnn.utils.runtime_safety.sandbox import (
    SandboxAdmissionError as SandboxAdmissionError,
)
from gnn.utils.runtime_safety.sandbox import (
    resolve_sandbox as resolve_sandbox,
)

__all__ = [
    "SANDBOX_MODES",
    "SandboxSpec",
    "detect_sandbox",
    "wrap_command",
    "run_sandboxed",
]
