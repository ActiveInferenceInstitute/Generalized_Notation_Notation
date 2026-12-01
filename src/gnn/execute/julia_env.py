#!/usr/bin/env python3
"""
Julia environment resolution for GNN Step 12.

Owns the committed Julia project environments for Julia-backed frameworks,
the rendered-script command builder, and the Julia package availability
check. Extracted from ``execute.processor``.
"""

import logging
from typing import List, Optional

# The headless subprocess environment and the committed-project lookup live in
# the standard-library leaf next to the julia probe, so the framework probe in
# ``gnn.utils`` loads the committed project without importing this package.
# These are the same objects.
from gnn.utils.runtime_safety.julia_probe import (
    GKSWSTYPE_HEADLESS as GKSWSTYPE_HEADLESS,
)
from gnn.utils.runtime_safety.julia_probe import GKSWSTYPE_VAR as GKSWSTYPE_VAR
from gnn.utils.runtime_safety.julia_probe import _julia_project_for_framework
from gnn.utils.runtime_safety.julia_probe import (
    julia_subprocess_env as julia_subprocess_env,
)

from .types import ScriptExecutionContext

logger = logging.getLogger(__name__)


def _build_script_execution_command(
    context: ScriptExecutionContext, sandbox_prefix: List[str]
) -> List[str]:
    """Build an explicit, reproducible command for a rendered script."""
    command = list(sandbox_prefix)
    if context.executor == "julia":
        project_dir = _julia_project_for_framework(context.framework)
        if project_dir is None:
            raise ValueError(
                f"No committed Julia project is registered for {context.framework}"
            )
        command.extend(
            [
                context.executor,
                "--startup-file=no",
                f"--project={project_dir}",
                context.script_path.name,
            ]
        )
        return command
    command.extend([context.executor, context.script_path.name])
    return command


def check_julia_dependencies(
    verbose: bool,
    log: Optional[logging.Logger] = None,
    frameworks: Optional[List[str]] = None,
) -> bool:
    """Check if required Julia packages are available.

    Args:
        verbose: Enable verbose logging.
        log: Optional logger instance; defaults to module logger if not provided.

    Returns:
        True if dependencies ok, False otherwise.
    """
    from gnn.utils.runtime_safety.framework_availability import (
        FRAMEWORK_JULIA_PACKAGES,
        check_framework,
    )

    log = log or logger
    for framework in sorted(set(frameworks or FRAMEWORK_JULIA_PACKAGES)):
        if framework not in FRAMEWORK_JULIA_PACKAGES:
            log.warning("Unknown Julia framework '%s'; skipping check", framework)
            continue
        status = check_framework(framework, logger=log)
        if not status.available:
            if verbose:
                log.warning(
                    "Julia readiness failed for %s: %s (%s)",
                    framework,
                    status.reason,
                    status.reason_code,
                )
            return False
    return True
