#!/usr/bin/env python3
"""
Shared pre-execution security gate for GNN rendered-script execution.

RED_TEAM_REVIEW V-01/V-06: rendered code must be scanned BEFORE it runs.
Historically only the Step 12 processor path (``execute.processor``) applied
this gate; the ``GNNExecutor`` dispatch path behind the MCP tools
(``execute_gnn_model_mcp`` → ``execute_simulation_from_gnn``) ran scripts
with no scan at all. This module extracts the gate into ONE helper so both
call sites share identical semantics:

- Default: scan via ``gnn.security.processor.scan_script_for_execution`` and
  block on any finding at or above the configured severity.
- ``GNN_ALLOW_UNSAFE_EXEC=1``: explicit operator opt-out, honored at every
  supported script call site. Language admission and the bounded R policy remain mandatory.
- Import failure of the security module: hard-block (fail closed), never
  silently skip. A missing scanner must not become a silent bypass.
Lean dispatch (``GNNExecutor`` → ``execute_gnn_model(..., "lean")``) executes
``.md`` and ``.lean`` documents through the fep-lean bridge. Its
document inputs are checked for fenced ``python``/``julia`` blocks using the
same rendered-script verdict machinery. Prose and GNN-notation fences are data.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)

#: Environment escape hatch: set to "1" to bypass the pre-execution security
#: gate (trusted-local research use only; see SECURITY.md).
GNN_ALLOW_UNSAFE_EXEC_ENV = "GNN_ALLOW_UNSAFE_EXEC"


# Markdown documents dispatched to the Lean verifier (``fep-lean bridge
# verify-document``) are not inert data: their fenced code blocks are
# executable-shaped content. Only these fence languages are scanned; prose and
# GNN-notation fences are data.
_SCANNED_FENCE_SUFFIX: dict[str, str] = {
    "python": ".py",
    "py": ".py",
    "julia": ".jl",
    "jl": ".jl",
}
_FENCE_RE = re.compile(
    r"^[ \t]*```[ \t]*([A-Za-z0-9_+-]+)[^\n]*\n(.*?)(?:^[ \t]*```|\Z)",
    re.MULTILINE | re.DOTALL,
)
__all__ = ["check_script_allowed", "allow_unsafe_exec", "GNN_ALLOW_UNSAFE_EXEC_ENV"]


def allow_unsafe_exec() -> bool:
    """Whether the operator has explicitly opted out of the pre-exec gate."""
    return os.environ.get(GNN_ALLOW_UNSAFE_EXEC_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _blocked(
    reason: str, findings: list[dict[str, Any]] | None = None
) -> Dict[str, Any]:
    """Return a uniform refusal even if the validator supplied no findings."""
    return {
        "ok": False,
        "overridden": False,
        "blocked": findings or [],
        "error_type": "SecurityGateBlocked",
        "reason": reason,
    }


def _checked_scan(path: Path, scanner: Any) -> Dict[str, Any]:
    """Require a complete positive receipt; a missing verdict never authorizes execution."""
    verdict = scanner(path)
    if not isinstance(verdict, dict):
        return _blocked("Security scanner returned no verdict")
    blocked = verdict.get("blocked")
    if not isinstance(blocked, list) or any(not isinstance(b, dict) for b in blocked):
        return _blocked("Invalid security findings")
    if blocked:
        detail = "; ".join(
            f"{b.get('vulnerability_type', 'unknown')}@{b.get('line', '?')}"
            for b in blocked[:5]
        )
        return _blocked(detail, blocked)
    findings = verdict.get("findings")
    if (
        verdict.get("ok") is not True
        or verdict.get("decision") != "allow"
        or verdict.get("block_on") != "high"
        or not isinstance(findings, list)
        or any(
            not isinstance(item, dict)
            or item.get("severity") not in {"info", "low", "medium"}
            for item in findings
        )
        or verdict.get("scanned") is not True
    ):
        return _blocked("Security scanner did not confirm a complete scan")
    return {"ok": True, "overridden": False, "blocked": [], "reason": ""}


def check_script_allowed(
    script_path: Path, *, expected_suffix: str | None = None
) -> Dict[str, Any]:
    """Scan ``script_path`` and return a uniform gate verdict.

    Returns a dict with keys:

    - ``ok`` (bool): True iff execution may proceed.
    - ``overridden`` (bool): True when ``GNN_ALLOW_UNSAFE_EXEC`` bypassed
      the scan.
    - ``blocked`` (list): scanner finding dicts (empty when allowed or
      unavailable).
    - ``reason`` (str): human-readable detail for a block (or the override).
    - ``error_type`` (str, on block): always ``"SecurityGateBlocked"``.

    The dispatch selects the expected language before a scan or override.
    Document scanning is specific to Lean. The R profile is specific to
    the direct bnlearn runner.
    """
    suffix = script_path.suffix.lower()
    if (
        suffix not in {".py", ".jl", ".md", ".lean", ".r"}
        or (expected_suffix is not None and suffix != expected_suffix)
        or (suffix in {".md", ".lean", ".r"} and expected_suffix != suffix)
    ):
        return _blocked(
            f"Expected {expected_suffix or 'a supported executable'} for this dispatch",
            [
                {
                    "vulnerability_type": "Unsupported executable script type",
                    "detection_method": "file_type_policy",
                    "severity": "high",
                    "line": 0,
                }
            ],
        )
    if suffix != ".r" and allow_unsafe_exec():
        return {
            "ok": True,
            "overridden": True,
            "blocked": [],
            "reason": "GNN_ALLOW_UNSAFE_EXEC set; pre-exec security gate bypassed",
        }

    try:
        from gnn.security.processor import scan_script_for_execution

        if suffix in {".md", ".lean"}:
            return _scan_lean_document(script_path, scan_script_for_execution)
        return _checked_scan(script_path, scan_script_for_execution)
    except (
        ImportError,
        OSError,
        UnicodeError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        logger.error("Pre-exec security scanner unavailable or failed: %s", exc)
        return _blocked("Security scanner unavailable or failed; refusing execution")


def _scan_lean_document(
    document_path: Path, scan_script_for_execution: Any
) -> Dict[str, Any]:
    """Scan a document destined for Lean (fep-lean bridge) verification.

    Lean dispatch executes markdown documents, so the same gate must apply.
    GNN documents are prose plus fenced notation, which the scanner cannot
    parse as code — only fenced ``python``/``julia`` blocks are executable-
    shaped, so each of those is written to a temp file with its real suffix
    and scanned with the exact ``.py``/``.jl`` verdict machinery. An unparseable
    fence fails closed, just like a rendered script.

    Unreadable documents fail closed.
    """
    try:
        if not document_path.is_file():
            raise OSError("a regular Lean document is required")
        content = document_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        logger.error("Pre-exec security gate could not read %s: %s", document_path, exc)
        return {
            "ok": False,
            "overridden": False,
            "blocked": [],
            "error_type": "SecurityGateBlocked",
            "reason": f"Lean document unreadable, refusing to execute ({exc})",
        }

    for match in _FENCE_RE.finditer(content):
        suffix = _SCANNED_FENCE_SUFFIX.get(match.group(1).lower())
        if suffix is None:
            continue
        block = match.group(2)
        with tempfile.NamedTemporaryFile(
            "w", suffix=suffix, delete=False, encoding="utf-8"
        ) as handle:
            handle.write(block)
            temp_path = Path(handle.name)
        try:
            verdict = _checked_scan(temp_path, scan_script_for_execution)
        finally:
            temp_path.unlink(missing_ok=True)
        if not verdict["ok"]:
            return verdict
    return {"ok": True, "overridden": False, "blocked": [], "reason": ""}
