"""The shared ``julia`` executable probe and headless subprocess environment.

Availability checks for setup, security scanning, integration diagnostics and
execution resolve the interpreter through :func:`julia_executable`. The probe
lives in this standard-library-only leaf so that ``gnn.setup``,
``gnn.security``, ``gnn.integration`` and the framework probes in
``gnn.utils`` can ask whether Julia is present without importing
``gnn.execute``. The headless subprocess environment
(:func:`julia_subprocess_env`) and the lookup of the committed Julia project
for a framework live here for the same reason: the framework probe loads the
committed project headlessly. ``gnn.execute.julia_setup`` and
``gnn.execute.julia_env`` re-export the same function objects and own
everything that actually runs Julia (version checks, project setup, the
rendered-script command).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Dict, Optional

__all__ = [
    "GKSWSTYPE_HEADLESS",
    "GKSWSTYPE_VAR",
    "julia_executable",
    "julia_subprocess_env",
]

GKSWSTYPE_VAR = "GKSwstype"

#: GR workspace type that renders headlessly (no gksqt Qt window): rendered
#: scripts may plot via Plots.jl/GR, and without it GR spawns the Qt window
#: process, which hangs indefinitely on display-less hosts (CI, agents).
GKSWSTYPE_HEADLESS = "100"


def julia_executable() -> Optional[str]:
    """Return the path to the ``julia`` executable, or ``None`` if not on PATH."""
    return shutil.which("julia")


def julia_subprocess_env(
    overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build the environment for one Julia subprocess.

    Parent environment plus the headless GR default ``GKSwstype=100``:
    forces Plots.jl/GR to render without the ``gksqt`` Qt window, which
    hangs indefinitely on display-less hosts. A ``GKSwstype`` already
    present in the caller's environment wins (explicit override).
    ``overrides`` (e.g. ``{"JULIA_PROJECT": ...}``) apply last and win
    over both.
    """
    env = dict(os.environ)
    env.setdefault(GKSWSTYPE_VAR, GKSWSTYPE_HEADLESS)
    if overrides:
        env.update(overrides)
    return env


def _julia_project_for_framework(framework: str) -> Optional[Path]:
    """Return the committed Julia environment for a supported framework.

    The environments ship with the execute package as
    ``gnn/execute/<framework>/{Project,Manifest}.toml``.
    """
    execute_dir = Path(__file__).resolve().parents[2] / "execute"
    projects = {
        "rxinfer": execute_dir / "rxinfer",
        "activeinference_jl": execute_dir / "activeinference_jl",
    }
    return projects.get(framework)
