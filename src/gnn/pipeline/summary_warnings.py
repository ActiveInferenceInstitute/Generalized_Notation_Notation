"""Bounded warning-line classification and reason extraction for pipeline steps."""

from __future__ import annotations

import re
from typing import Any

SAFE_WARNING_PATTERNS: tuple[str, ...] = (
    r"matplotlib.*?backend",
    r"using agg backend",
    r"no display",
    r"pymdp.*?not available",
    r"optional.*?dependency",
    r"plotly.*?not available",
    r"numpy.*?not available",
    r"seaborn.*?not available",
    r"bokeh.*?not available",
    r"d2.*?not available",
    r"d2 cli.*?not available",
    r"d2 visualizer.*?not available",
    r"d2 cli.*?install",
    r"interactive.*?limited",
    r"numeric.*?limited",
    r"warnings: 0",
    r"optional test tooling not installed",
)

WARNING_PATTERN = re.compile(r"(WARNING|⚠️|warn(?:ing)?s?)(?=[: \t\]\)]|$)", re.I)
SAFE_WARNING_PATTERN = re.compile(
    "|".join(f"({pattern})" for pattern in SAFE_WARNING_PATTERNS),
    re.IGNORECASE,
)

# Bounded warning-reason capture keeps recorded evidence small next to captured
# step output while distinguishing "no warnings" from unattributed warnings.
WARNING_REASON_LIMIT = 8
WARNING_REASON_MAX_CHARS = 200
_ANSI_ESCAPE_PATTERN = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TIMESTAMP_PREFIX_PATTERN = re.compile(
    r"^\s*(?:\[?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\]?[\s:,-]*)+"
)


def _warning_lines(step_result: dict[str, Any]) -> list[str]:
    """Return every line of a step's captured output that mentions a warning."""
    combined_output = (
        f"{step_result.get('stdout', '')}\n{step_result.get('stderr', '')}"
    )
    return [
        line for line in combined_output.splitlines() if WARNING_PATTERN.search(line)
    ]


def _normalize_warning_reason(line: str) -> str:
    """Normalize one warning line into a stable, bounded reason string.

    Drops ANSI escapes and a leading log timestamp, collapses whitespace, and
    caps the result at ``WARNING_REASON_MAX_CHARS`` so two runs of the same
    warning compare equal and one entry stays small.
    """
    text = _TIMESTAMP_PREFIX_PATTERN.sub("", _ANSI_ESCAPE_PATTERN.sub("", line))
    return re.sub(r"\s+", " ", text).strip()[:WARNING_REASON_MAX_CHARS]


def _bounded_warning_reasons(lines: list[str]) -> tuple[list[str], int, bool]:
    """Return the bounded, deduplicated reasons for one step entry.

    Returns the first ``WARNING_REASON_LIMIT`` distinct reasons in first-seen
    order, the number of distinct reasons found, and whether that list was
    truncated.
    """
    reasons: list[str] = []
    seen: set[str] = set()
    for line in lines:
        reason = _normalize_warning_reason(line)
        if reason and reason not in seen:
            seen.add(reason)
            reasons.append(reason)
    return (
        reasons[:WARNING_REASON_LIMIT],
        len(reasons),
        len(reasons) > WARNING_REASON_LIMIT,
    )


def _step_has_actionable_warning(step_result: dict[str, Any]) -> bool:
    """Return true when step output contains warnings not on the safe-noise list."""
    return any(
        not SAFE_WARNING_PATTERN.search(line) for line in _warning_lines(step_result)
    )


def _record_warning_reasons(step_result: dict[str, Any], has_warning: bool) -> None:
    """Record bounded warning reasons and where they came from.

    ``warning_reason_source`` is written on every step, so an absent reason list
    is never ambiguous: ``step_output_scan`` (actionable lines found in
    stdout/stderr), ``step_declaration`` (the step reported its own warnings),
    ``exit_code_only`` (a ``SUCCESS_WITH_WARNINGS`` status with no captured
    text, i.e. the exit-code route), or ``none``. ``warning_reasons`` and its
    count/truncation flags are written only when reasons exist.
    """
    reasons: list[str] = []
    count = 0
    truncated = False
    source = "none"
    if has_warning:
        actionable = [
            line
            for line in _warning_lines(step_result)
            if not SAFE_WARNING_PATTERN.search(line)
        ]
        reasons, count, truncated = _bounded_warning_reasons(actionable)
        if reasons:
            source = "step_output_scan"
    if not reasons:
        declared = (
            step_result.get("warnings") or step_result.get("dependency_warnings") or []
        )
        declared_lines = (
            [str(item) for item in declared]
            if isinstance(declared, (list, tuple))
            else [str(declared)]
        )
        reasons, count, truncated = _bounded_warning_reasons(declared_lines)
        if reasons:
            source = "step_declaration"
        elif step_result.get("status") == "SUCCESS_WITH_WARNINGS":
            source = "exit_code_only"
    step_result["warning_reason_source"] = source
    if reasons:
        step_result["warning_reasons"] = reasons
        step_result["warning_reason_count"] = count
        step_result["warning_reasons_truncated"] = truncated
