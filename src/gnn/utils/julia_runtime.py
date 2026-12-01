#!/usr/bin/env python3
"""Runtime bridge for framework execution shared with analysis-side runners.

``gnn.analysis.rxinfer.cross_framework`` renders and executes GNN models
across RxInfer.jl, PyMDP, and ActiveInference.jl, but must not import the
``gnn.execute`` package statically: the executor/runner stack is heavy at
import time and is execute-owned. :class:`FrameworkRuntime` is the small
frozen handle an execute-owning caller passes in. The stock handle is built by
:func:`gnn.execute.julia_runtime.default_julia_runtime`, which the analysis
side resolves at call time; this module imports nothing from ``gnn``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FrameworkRuntime:
    """Execute-side runtime bridge injected into framework runners.

    Carries the ``gnn.execute`` capabilities the runners need — the
    canonical julia probe, the headless julia subprocess environment, the
    shared subprocess envelope, and the pre-execution security gate — so
    consumers never import ``gnn.execute`` directly.

    The gate is bound lazily: :attr:`load_security_gate` is a zero-arg
    loader returning the gate function, so a broken execute package still
    yields the per-framework fail-closed verdict instead of crashing the
    caller. :attr:`never_started` is the subprocess-envelope contract
    sentinel (the ``return_code`` value for a process that never ran);
    the default matches ``gnn.execute.subprocess_envelope.NEVER_STARTED``.
    """

    julia_executable: Callable[[], str | None]
    julia_subprocess_env: Callable[[], dict[str, str]]
    run_envelope: Callable[..., dict[str, Any]]
    load_security_gate: Callable[[], Callable[[Path], dict[str, Any]]]
    never_started: int = -1


__all__ = ["FrameworkRuntime"]
