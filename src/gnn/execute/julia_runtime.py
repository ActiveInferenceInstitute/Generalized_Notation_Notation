"""Stock Julia runtime handle for analysis-side framework runners.

``gnn.analysis.rxinfer.cross_framework`` renders and executes GNN models
across RxInfer.jl, PyMDP, and ActiveInference.jl through the small frozen
:class:`~gnn.utils.julia_runtime.FrameworkRuntime` handle.
:func:`default_julia_runtime` binds the execute-owned capabilities into that
handle: the julia probe, the headless subprocess environment, the shared
subprocess envelope and the pre-execution security gate. It lives here, with
the security gate it binds, so ``gnn.utils`` never imports ``gnn.execute``;
callers resolve it at call time so importing the analysis stack never pays
the executor/runner import cost.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from gnn.utils.julia_runtime import FrameworkRuntime

__all__ = ["default_julia_runtime"]


def default_julia_runtime() -> FrameworkRuntime:
    """Resolve the stock runtime from the execute-owning modules.

    The bindings are resolved here, at call time, so a broken execute package
    surfaces at comparison time (a per-framework gate-unavailable verdict, or
    an envelope import error) and never at analysis import time.
    """
    from gnn.execute.julia_env import julia_subprocess_env
    from gnn.execute.julia_setup import julia_executable
    from gnn.execute.subprocess_envelope import NEVER_STARTED, run_subprocess_envelope

    def _load_security_gate() -> Callable[[Path], dict[str, Any]]:
        # Bound lazily rather than eagerly: importing
        # ``gnn.execute.security_gate`` routes through the full execute
        # package init, and its failure must stay a per-framework
        # gate-unavailable outcome, not a construction crash.
        from gnn.execute.security_gate import check_script_allowed

        return check_script_allowed

    return FrameworkRuntime(
        julia_executable=julia_executable,
        julia_subprocess_env=julia_subprocess_env,
        run_envelope=run_subprocess_envelope,
        load_security_gate=_load_security_gate,
        never_started=NEVER_STARTED,
    )
