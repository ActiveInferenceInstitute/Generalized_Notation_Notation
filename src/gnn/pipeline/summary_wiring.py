"""Summary/report/perf wiring for the GNN pipeline runner.

Extracted verbatim from ``gnn/main.py`` (SCOPE M-01 band slice, wave 3):
summary/report/performance helpers, ``execute_pipeline_step``, and the
``parse_step_list`` / ``get_environment_info`` / ``validate_pipeline_summary``
tail helpers. ``gnn.main`` re-exports these names for backward compatibility
(``gnn.pipeline.execution`` calls ``main.execute_pipeline_step``).

``PIPELINE_REPORT.md`` rendering (:func:`generate_pipeline_report`) lives here
with its producer, so ``gnn.pipeline`` never imports ``gnn.report``;
:mod:`gnn.report.pipeline_report` re-exports it for existing importers.
"""

import json
import logging
import os
import re
import sys
import time
from copy import copy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, cast

from gnn.pipeline.artifact_ownership import current_artifact_files
from gnn.pipeline.report_evidence import ReportEvidence, load_report_evidence
from gnn.pipeline.step_prerequisites import validate_step_prerequisites
from gnn.utils.arguments.pipeline_arguments import PipelineArguments
from gnn.utils.arguments.step_config import StepConfiguration
from gnn.utils.errors.error_handling import (
    is_critical_pipeline_step,
)
from gnn.utils.errors.error_handling import (
    pipeline_exit_code as _shared_pipeline_exit_code,
)
from gnn.utils.errors.error_handling import (
    status_from_exit_code as _shared_status_from_exit_code,
)
from gnn.utils.logging_utils import (
    PipelineProgressTracker,
    log_pipeline_summary,
    log_step_error,
)
from gnn.utils.observability.visual_logging import (
    print_completion_summary,
    print_step_summary,
)
from gnn.utils.runtime_safety.resource_manager import get_current_memory_usage

_module_logger = logging.getLogger(__name__)
# PIPELINE_REPORT.md rendering keeps its historical logger name so log
# routing and filters configured for ``gnn.report.pipeline_report`` still apply.
_report_logger = logging.getLogger("gnn.report.pipeline_report")

STRUCTURED_LOGGING_AVAILABLE = True


def _late_main(name: str) -> Any:
    """Resolve ``name`` through ``gnn.main`` at call time.

    These call sites historically resolved module globals in ``gnn.main``;
    tests monkeypatch ``gnn.main.<name>`` to intercept them. The function-level
    import avoids the ``gnn.main`` <-> ``summary_wiring`` import cycle.
    """
    import gnn.main

    return getattr(gnn.main, name)


def _derive_critical_scripts() -> set[str]:
    """Return script filenames marked critical by StepConfiguration metadata."""
    return {
        f"{step_name}.py"
        for step_name, config in StepConfiguration.STEP_CONFIGS.items()
        if config.get("critical", is_critical_pipeline_step(step_name))
    }


# Metadata-driven cache used by the orchestrator hot path. The critical-step
# contract lives in StepConfiguration and utils.errors.error_handling; do not maintain
# a second hand-written critical-step list here.
CRITICAL_SCRIPTS: set[str] = _derive_critical_scripts()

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

# Bounded warning-reason capture. A step's status alone cannot distinguish "no
# warnings" from "a warning we could not attribute": both used to share one empty
# representation. These limits keep the recorded evidence small next to the step
# output already persisted in the same entry (tens to hundreds of KB per step).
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


def step_number_from_script_name(script_name: str) -> int:
    """Return the numeric step encoded in an ``N_*.py`` script filename.

    Args:
        script_name: Script filename such as ``"11_render.py"``.

    Returns:
        The leading step number, or ``-1`` for non-numbered names.
    """
    match = re.match(r"^(\d+)_", script_name)
    return int(match.group(1)) if match else -1


def _read_input_config(config_path: Path) -> dict[str, Any]:
    """Load and parse a pipeline YAML config file.

    Args:
        config_path: Path to the YAML config (typically ``input/config.yaml``).

    Returns:
        Parsed config mapping; ``{}`` when the file is absent.

    Raises:
        Exception: Propagates YAML/import errors to the caller, which owns
            the failure-reporting policy (warning vs. debug).
    """
    if not config_path.exists():
        return {}

    import yaml

    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def _log_pipeline_step_start(
    actual_step_number: int,
    script_name: str,
    description: str,
    total_steps: int,
    progress_tracker: Optional[PipelineProgressTracker],
    logger: logging.Logger,
) -> None:
    """Log step start through structured logging when available."""
    if STRUCTURED_LOGGING_AVAILABLE and progress_tracker:
        progress_tracker.start_step(actual_step_number, description)
        from gnn.utils.logging_utils import (
            log_step_start as structured_log_step_start,
        )

        structured_log_step_start(
            logger,
            f"Starting {description}",
            step_number=actual_step_number,
            total_steps=total_steps,
            script_name=script_name,
        )
    else:
        logger.info(f"🔄 Executing step {actual_step_number}: {description}")


def _annotate_step_result(
    step_result: dict[str, Any],
    actual_step_number: int,
    script_name: str,
    description: str,
    step_start_datetime: datetime,
    step_end_datetime: datetime,
    step_duration: float,
) -> None:
    """Attach timing and standard metadata to a raw step result."""
    step_result.update(
        {
            "step_number": actual_step_number,
            "script_name": script_name,
            "description": description,
            "start_time": step_start_datetime.isoformat(),
            "end_time": step_end_datetime.isoformat(),
            "duration_seconds": step_duration,
            "exit_code": step_result.get("exit_code", 0),
            "retry_count": step_result.get("retry_count", 0),
            "prerequisite_check": step_result.get("prerequisite_check", True),
            "dependency_warnings": step_result.get("dependency_warnings", []),
            "recoverable": step_result.get("recoverable", False),
            "memory_usage_mb": step_result.get("memory_usage_mb", 0.0),
            "peak_memory_mb": step_result.get("peak_memory_mb", 0.0),
            "memory_delta_mb": step_result.get("memory_delta_mb", 0.0),
        }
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


def _update_performance_summary(
    pipeline_summary: dict[str, Any],
    step_result: dict[str, Any],
    script_name: str,
    has_warning: bool,
    total_steps: int,
) -> None:
    """Update aggregate counts and peak memory after a step finishes."""
    perf_summary = pipeline_summary["performance_summary"]
    complete = {
        step.get("script_name")
        for step in pipeline_summary.get("steps", [])
        if step.get("status") in ("SUCCESS", "SUCCESS_WITH_WARNINGS", "SKIPPED")
    }
    pipeline_summary["unfinished_steps"] = [
        script
        for script in pipeline_summary.get("planned_steps", [])
        if script not in complete
    ]
    if step_result["status"] in ("SUCCESS", "SUCCESS_WITH_WARNINGS", "SKIPPED"):
        perf_summary["successful_steps"] += 1
    elif step_result["status"] == "FAILED":
        perf_summary["failed_steps"] += 1
        if script_name in CRITICAL_SCRIPTS and step_result.get("exit_code", 0) != 0:
            perf_summary["critical_failures"] += 1

    if has_warning or step_result.get("status") == "SUCCESS_WITH_WARNINGS":
        perf_summary["warnings"] += 1

    step_memory = step_result.get("memory_usage_mb", 0.0)
    step_peak_memory = step_result.get("peak_memory_mb", 0.0)
    perf_summary["peak_memory_mb"] = max(
        step_memory,
        step_peak_memory,
        perf_summary["peak_memory_mb"],
    )
    perf_summary["total_steps"] = total_steps


def _log_pipeline_step_completion(
    actual_step_number: int,
    description: str,
    step_result: dict[str, Any],
    step_duration: float,
    progress_tracker: Optional[PipelineProgressTracker],
    logger: logging.Logger,
) -> None:
    """Print and log the completion state for one pipeline step."""
    status_for_logging = step_result["status"]
    step_stats: dict[str, Any] = {
        "Status": status_for_logging,
        "Duration": f"{step_duration:.2f}s",
        "Memory": f"{step_result.get('peak_memory_mb', 0):.1f}MB",
        "Exit Code": step_result.get("exit_code", 0),
    }
    print_step_summary(
        actual_step_number,
        description,
        status_for_logging,
        step_duration,
        step_stats,
    )

    if status_for_logging == "SKIPPED":
        reason = step_result.get("skip_reason") or step_result.get("stdout", "")
        logger.info("⏭️ %s skipped: %s", description, str(reason).strip())
        return

    if STRUCTURED_LOGGING_AVAILABLE and progress_tracker:
        if "WARNING" in status_for_logging:
            from gnn.utils.logging_utils import (
                log_step_warning as structured_log_step_warning,
            )

            structured_log_step_warning(
                logger,
                f"{description} completed with warnings",
                step_number=actual_step_number,
                duration=step_duration,
                status=status_for_logging,
            )
        elif status_for_logging.startswith("SUCCESS"):
            from gnn.utils.logging_utils import (
                log_step_success as structured_log_step_success,
            )

            structured_log_step_success(
                logger,
                f"{description} completed",
                step_number=actual_step_number,
                duration=step_duration,
                status=status_for_logging,
            )
        else:
            from gnn.utils.logging_utils import (
                log_step_error as structured_log_step_error,
            )

            structured_log_step_error(
                logger,
                f"{description} failed",
                step_number=actual_step_number,
                duration=step_duration,
                status=status_for_logging,
            )
        return

    if status_for_logging == "PARTIAL_SUCCESS" or (
        isinstance(status_for_logging, str) and "WARNING" in status_for_logging
    ):
        logger.warning(
            f"⚠️ Step {actual_step_number} completed with warnings in {step_duration:.2f}s"
        )
    elif str(status_for_logging).startswith("SUCCESS"):
        logger.info(
            f"✅ Step {actual_step_number} completed successfully in {step_duration:.2f}s"
        )
    else:
        logger.error(
            f"❌ Step {actual_step_number} failed with status: {status_for_logging}"
        )


def _record_step_result(
    step_result: dict[str, Any],
    summary_step_number: int,
    script_name: str,
    description: str,
    step_start_datetime: datetime,
    step_end_datetime: datetime,
    step_duration: float,
    pipeline_summary: dict[str, Any],
    total_steps: int,
    progress_tracker: Optional[PipelineProgressTracker],
    logger: logging.Logger,
) -> None:
    """Annotate, warning-upgrade, record, and log one finished pipeline step.

    Shared tail of the serial and parallel execution paths so both record
    identical summary entries.
    """
    _annotate_step_result(
        step_result,
        summary_step_number,
        script_name,
        description,
        step_start_datetime,
        step_end_datetime,
        step_duration,
    )

    has_warning = _step_has_actionable_warning(step_result)
    if step_result["status"] == "SUCCESS" and has_warning:
        step_result["status"] = "SUCCESS_WITH_WARNINGS"
    _record_warning_reasons(step_result, has_warning)

    # Receipt: record which execution mode produced this step entry. The
    # consolidated executor stamps "consolidated" on its own receipts.
    step_result.setdefault("execution_mode", "subprocess")

    pipeline_summary["steps"].append(step_result)
    _update_performance_summary(
        pipeline_summary,
        step_result,
        script_name,
        has_warning,
        total_steps,
    )
    from gnn.pipeline.run_context import current_run_context

    context = current_run_context()
    if context is not None:
        from gnn.pipeline._io import atomic_write_text

        atomic_write_text(
            Path(context.output_root) / "00_pipeline_summary" / "current_summary.json",
            json.dumps(pipeline_summary, indent=2, default=str),
        )
    _log_pipeline_step_completion(
        summary_step_number,
        description,
        step_result,
        step_duration,
        progress_tracker,
        logger,
    )


def _consolidated_step_selected(
    script_name: str,
    args: PipelineArguments,
    pipeline_summary: dict[str, Any],
) -> bool:
    """Decide the execution mode for one serial step under --consolidated-steps.

    Strictly opt-in: when the flag is off, or the executor declines the step
    (not in the consolidated whitelist, or testing-matrix folder dispatch is
    active), the canonical subprocess path runs unchanged.
    """
    if getattr(args, "file_workers", 1) > 1 and script_name in {
        "3_gnn.py",
        "5_type_checker.py",
    }:
        # The step supervisor must retain a killable boundary around its pool.
        return False
    if os.environ.get("GNN_RUN_CONTEXT_FILE"):
        # Threads cannot enforce filesystem quiescence at a hard step deadline.
        # Budgeted top-level invocations keep a killable process boundary.
        return False
    if not getattr(args, "consolidated_steps", False):
        return False
    from gnn.pipeline.step_executor import can_execute_in_process

    return can_execute_in_process(
        script_name,
        args,
        pipeline_config=pipeline_summary.get("identity_config", {}).get("input_config"),
    )


def _finalize_pipeline_summary(pipeline_summary: dict[str, Any]) -> None:
    """Set end time, duration, and final overall status."""
    end_time_dt = datetime.now()
    pipeline_summary["end_time"] = end_time_dt.isoformat()
    pipeline_summary["total_duration_seconds"] = _elapsed_run_duration(
        pipeline_summary, end_time_dt
    )

    perf_summary = pipeline_summary["performance_summary"]
    timeout_steps = [
        step
        for step in pipeline_summary.get("steps", [])
        if step.get("stop_reason") in ("total_timeout", "step_timeout")
    ]
    if timeout_steps:
        pipeline_summary["overall_status"] = "FAILED"
        pipeline_summary["stop_reason"] = timeout_steps[0]["stop_reason"]
    elif perf_summary["critical_failures"] > 0:
        pipeline_summary["overall_status"] = "FAILED"
    elif perf_summary["failed_steps"] > 0:
        total_steps = perf_summary["total_steps"]
        failed_ratio = perf_summary["failed_steps"] / total_steps if total_steps else 0

        if failed_ratio > 0.5:
            pipeline_summary["overall_status"] = "FAILED"
        else:
            pipeline_summary["overall_status"] = "PARTIAL_SUCCESS"
    elif perf_summary.get("warnings", 0) > 0 or any(
        step.get("status") == "SUCCESS_WITH_WARNINGS"
        for step in pipeline_summary.get("steps", [])
    ):
        pipeline_summary["overall_status"] = "SUCCESS_WITH_WARNINGS"
    else:
        pipeline_summary["overall_status"] = "SUCCESS"


def _pipeline_exit_code(overall_status: str) -> int:
    """Map final pipeline status to the public process exit contract."""
    return _shared_pipeline_exit_code(overall_status)


def _elapsed_run_duration(summary: dict[str, Any], end_time: datetime) -> float:
    """Measure live elapsed time independently of host wall clock adjustments."""
    if "start_monotonic" in summary:
        return time.monotonic() - float(summary["start_monotonic"])
    return (end_time - datetime.fromisoformat(summary["start_time"])).total_seconds()


def _status_from_step_exit_code(
    exit_code: int, dependency_warnings: Optional[list[Any]] = None
) -> str:
    """Map a child step exit code to the pipeline step status contract."""
    return _shared_status_from_exit_code(exit_code, dependency_warnings)


def _pipeline_summary_path(output_dir: Path) -> Path:
    """Return the canonical pipeline execution summary path."""
    return output_dir / "00_pipeline_summary" / "pipeline_execution_summary.json"


def _write_performance_dashboard(
    summary_path: Path,
    pipeline_summary: dict[str, Any],
    logger: logging.Logger,
) -> None:
    """Render the D3 performance dashboard when the template is available."""
    try:
        template_path = Path(__file__).parent / "performance_dashboard.template.html"
        if template_path.exists():
            template_content = template_path.read_text()
            # HTML parses closing script tags before JavaScript parses its
            # strings. Preserve JSON values while preventing model/provider
            # text from escaping this inline script element.
            json_payload = (
                json.dumps(pipeline_summary, ensure_ascii=True)
                .replace("<", "\\u003c")
                .replace(">", "\\u003e")
                .replace("&", "\\u0026")
            )
            final_html = template_content.replace("{SUMMARY_JSON}", json_payload)
            db_path = summary_path.parent / "performance_dashboard.html"
            from gnn.pipeline._io import atomic_write_text

            atomic_write_text(db_path, final_html)
            logger.info(f"📊 D3 Performance Dashboard rendered to: {db_path}")
    except Exception as e:
        if os.environ.get("GNN_RUN_CONTEXT_FILE"):
            raise
        logger.warning(f"Could not render performance dashboard: {e}")


def _write_final_pipeline_report(
    output_dir: Path,
    summary_path: Path,
    logger: logging.Logger,
) -> None:
    """Regenerate the final pipeline report from the final summary."""
    try:
        from gnn.pipeline._io import atomic_write_text

        report_path = output_dir / "PIPELINE_REPORT.md"
        atomic_write_text(
            report_path,
            generate_pipeline_report(
                output_dir,
                summary_path=summary_path,
                mode="final",
            ),
        )
        logger.info(f"📄 Final pipeline report written to: {report_path}")
    except Exception as e:
        if os.environ.get("GNN_RUN_CONTEXT_FILE"):
            raise
        logger.warning(f"Could not render final pipeline report: {e}")


def _log_pipeline_summary_counts(
    pipeline_summary: dict[str, Any],
    logger: logging.Logger,
) -> None:
    """Log a compact success/failure count after saving the final summary."""
    steps = pipeline_summary["steps"]
    successful = sum(
        1 for step in steps if step["status"] in ("SUCCESS", "SUCCESS_WITH_WARNINGS")
    )
    failed = sum(1 for step in steps if step["status"] == "FAILED")
    logger.info(f"Summary: {successful}/{len(steps)} steps successful, {failed} failed")


def _save_minimal_pipeline_summary(
    summary_path: Path,
    pipeline_summary: dict[str, Any],
    error: Exception,
    logger: logging.Logger,
) -> None:
    """Persist a reduced summary when full summary rendering fails."""
    try:
        minimal_summary: dict[str, Any] = {
            "run_id": pipeline_summary.get("run_id", os.environ.get("GNN_RUN_ID")),
            "run_hash": pipeline_summary.get("run_hash"),
            "run_hash_schema": pipeline_summary.get("run_hash_schema"),
            "identity_config": pipeline_summary.get("identity_config"),
            "start_time": pipeline_summary.get("start_time"),
            "end_time": datetime.now().isoformat(),
            "overall_status": "FAILED",
            "error": str(error),
            "arguments": pipeline_summary.get("arguments", {}),
            "steps_count": len(pipeline_summary.get("steps", [])),
            "performance_summary": pipeline_summary.get("performance_summary", {}),
            "steps": pipeline_summary.get("steps", []),
        }
        from gnn.pipeline._io import atomic_write_text

        atomic_write_text(
            summary_path, json.dumps(minimal_summary, indent=4, default=str)
        )
        logger.info("Minimal summary saved as recovery")
    except Exception as fallback_error:
        logger.error(f"Failed to save even minimal summary: {fallback_error}")


def _write_pipeline_summary_outputs(
    args: PipelineArguments,
    config_pipeline_settings: dict[Any, Any],
    pipeline_summary: dict[str, Any],
    logger: logging.Logger,
) -> None:
    """Validate, save, index, and render all final pipeline summary artifacts."""
    from gnn.pipeline.hasher import RUN_HASH_SCHEMA, index_run, verify_indexed_run

    run_config = {
        "args": args.to_dict(),
        "pipeline": config_pipeline_settings,
        "identity_config": pipeline_summary.get("identity_config"),
        "run_hash_schema": pipeline_summary.get("run_hash_schema"),
    }
    summary_path = _pipeline_summary_path(args.output_dir)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving pipeline summary to: {summary_path}")

    try:
        if pipeline_summary.get("run_hash_schema") == RUN_HASH_SCHEMA:
            problems = verify_indexed_run(
                {
                    "run_hash": pipeline_summary.get("run_hash"),
                    "file_hashes": pipeline_summary.get("file_hashes"),
                    "config": run_config,
                }
            )
            if problems:
                raise ValueError(
                    "Run identity changed before publication: " + "; ".join(problems)
                )
        _late_main("validate_pipeline_summary")(pipeline_summary, logger)
        from gnn.pipeline._io import atomic_write_text

        atomic_write_text(
            summary_path, json.dumps(pipeline_summary, indent=4, default=str)
        )
        atomic_write_text(
            summary_path.parent / "current_summary.json",
            json.dumps(pipeline_summary, indent=4, default=str),
        )
        logger.info("Pipeline summary saved successfully")

        run_hash_value = pipeline_summary.get("run_hash")
        if isinstance(run_hash_value, str) and run_hash_value:
            index_run(
                run_hash=run_hash_value,
                summary_path=summary_path,
                config=run_config,
                file_hashes=pipeline_summary.get("file_hashes"),
            )

        _late_main("_write_performance_dashboard")(
            summary_path, pipeline_summary, logger
        )
        _late_main("_write_final_pipeline_report")(
            args.output_dir, summary_path, logger
        )
        _log_pipeline_summary_counts(pipeline_summary, logger)
    except Exception as e:
        logger.error(f"Failed to save pipeline summary: {e}")
        pipeline_summary["overall_status"] = "FAILED"
        pipeline_summary["steps_count"] = len(pipeline_summary.get("steps", []))
        _late_main("_save_minimal_pipeline_summary")(
            summary_path, pipeline_summary, e, logger
        )
        if os.environ.get("GNN_RUN_CONTEXT_FILE"):
            raise


def _print_pipeline_completion(
    pipeline_summary: dict[str, Any],
    progress_tracker: Optional[PipelineProgressTracker],
    logger: logging.Logger,
) -> None:
    """Print the final visual completion summary and structured log summary."""
    total_duration = float(pipeline_summary["total_duration_seconds"] or 0.0)
    perf_summary = pipeline_summary["performance_summary"]
    completion_stats: dict[str, Any] = {
        "Total Steps": len(pipeline_summary.get("steps", [])),
        "Successful": perf_summary["successful_steps"],
        "Failed": perf_summary["failed_steps"],
        "Warnings": perf_summary["warnings"],
        "Peak Memory": f"{perf_summary['peak_memory_mb']:.1f}MB",
        "Duration": f"{total_duration:.1f}s",
    }

    success = pipeline_summary["overall_status"] == "SUCCESS"
    print_completion_summary(success, total_duration, completion_stats)

    if STRUCTURED_LOGGING_AVAILABLE:
        if progress_tracker:
            logger.info(progress_tracker.get_overall_progress())
        log_pipeline_summary(logger, pipeline_summary)
    elif success:
        logger.info(f"🎯 Pipeline completed successfully in {total_duration:.2f}s")
    else:
        logger.info(f"⚠️ Pipeline completed with issues in {total_duration:.2f}s")


def _handle_pipeline_failure(
    error: Exception,
    args: PipelineArguments,
    pipeline_summary: dict[str, Any],
    logger: logging.Logger,
) -> int:
    """Invalidate all terminal claim surfaces after an invocation failure."""
    end_time_dt = datetime.now()
    pipeline_summary["end_time"] = end_time_dt.isoformat()
    pipeline_summary["overall_status"] = "FAILED"
    pipeline_summary["error"] = str(error)
    complete = {
        step.get("script_name")
        for step in pipeline_summary.get("steps", [])
        if step.get("status") in ("SUCCESS", "SUCCESS_WITH_WARNINGS", "SKIPPED")
    }
    pipeline_summary["unfinished_steps"] = [
        script
        for script in pipeline_summary.get("planned_steps", [])
        if script not in complete
    ]
    if isinstance(error, TimeoutError):
        pipeline_summary["stop_reason"] = "total_timeout"
    pipeline_summary["evidence_integrity"] = {"status": "failed", "error": str(error)}
    pipeline_summary["total_duration_seconds"] = _elapsed_run_duration(
        pipeline_summary, end_time_dt
    )

    summary_path = _pipeline_summary_path(args.output_dir)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    from gnn.pipeline._io import atomic_write_text

    try:
        from gnn.pipeline.finalization import record_failed_evidence

        record_failed_evidence(args.output_dir, pipeline_summary)
    except Exception as recovery_error:
        pipeline_summary.setdefault("finalization_errors", []).append(
            f"Failed evidence recovery: {recovery_error}"
        )
        logger.error("Failed evidence recovery: %s", recovery_error)
    atomic_write_text(summary_path, json.dumps(pipeline_summary, indent=4, default=str))
    atomic_write_text(
        summary_path.parent / "current_summary.json",
        json.dumps(pipeline_summary, indent=4, default=str),
    )
    try:
        from gnn.pipeline.hasher import index_run

        run_hash = pipeline_summary.get("run_hash")
        if isinstance(run_hash, str) and run_hash:
            index_run(
                run_hash,
                summary_path,
                config={
                    "args": args.to_dict(),
                    "identity_config": pipeline_summary.get("identity_config"),
                    "run_hash_schema": pipeline_summary.get("run_hash_schema"),
                },
                file_hashes=pipeline_summary.get("file_hashes"),
            )
    except Exception as index_error:
        logger.error("Could not index failed run: %s", index_error)
    try:
        _late_main("_write_performance_dashboard")(
            summary_path, pipeline_summary, logger
        )
    except Exception as dashboard_error:
        import html

        logger.error("Could not render failed dashboard: %s", dashboard_error)
        atomic_write_text(
            summary_path.parent / "performance_dashboard.html",
            "<!doctype html><title>Pipeline FAILED</title><h1>FAILED</h1><pre>"
            + html.escape(json.dumps(pipeline_summary, indent=2, default=str))
            + "</pre>",
        )
    try:
        _late_main("_write_final_pipeline_report")(
            args.output_dir, summary_path, logger
        )
    except Exception as report_error:
        logger.error("Could not render failed report: %s", report_error)
        atomic_write_text(
            args.output_dir / "PIPELINE_REPORT.md",
            f"# Pipeline Report\n\n**Status**: FAILED\n\n"
            f"**Run ID**: {pipeline_summary.get('run_id')}\n\n"
            f"{error}\n\nReport rendering failed: {report_error}\n",
        )

    log_step_error(logger, f"Pipeline failed: {str(error)}")
    return 1


def _fail_pipeline_startup(error: Exception) -> int:
    """Report a failure raised before the run context existed.

    Args:
        error: The startup exception (for example an invalid step selection).

    Returns:
        The pipeline failure exit code (1).
    """
    log_step_error(_module_logger, f"Pipeline failed during startup: {error}")
    return 1


def execute_pipeline_step(
    script_name: str,
    args: PipelineArguments,
    logger: Any,
    *,
    run_id: Optional[str] = None,
    pipeline_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute a single pipeline step with comprehensive monitoring."""
    # Initialize performance tracking
    start_memory = get_current_memory_usage()
    peak_memory = start_memory

    step_result: dict[str, Any] = {
        "status": "UNKNOWN",
        "stdout": "",
        "stderr": "",
        "memory_usage_mb": 0.0,
        "peak_memory_mb": 0.0,
        "memory_delta_mb": 0.0,
        "exit_code": -1,
        "retry_count": 0,
        "prerequisite_check": True,
        "dependency_warnings": [],
    }

    try:
        # Load config.yaml once — used for both skip_steps (prereq validation) and testing_matrix
        config_skip_steps: list[Any] = []
        testing_matrix: dict[Any, Any] = {}
        try:
            _full_cfg = (
                pipeline_config
                if pipeline_config is not None
                else _late_main("_read_input_config")(Path("input/config.yaml"))
            )
            config_skip_steps = _full_cfg.get("pipeline", {}).get("skip_steps", [])
            testing_matrix = _full_cfg.get("testing_matrix", {})
        except Exception as e:
            logger.debug(f"Could not parse input/config.yaml: {e}")

        # Validate step prerequisites
        prereq_result = validate_step_prerequisites(
            script_name, args, logger, skip_steps=config_skip_steps
        )
        step_result["prerequisite_check"] = prereq_result["passed"]
        step_result["dependency_warnings"] = prereq_result.get("warnings", [])

        # Log prerequisite warnings if any
        if prereq_result.get("warnings"):
            for warning in prereq_result["warnings"]:
                logger.warning(f"Prerequisite warning for {script_name}: {warning}")

        # Get script path
        script_path = Path(__file__).parent.parent / script_name

        # Workers inherit the invocation's data/configuration workspace and
        # interpreter. The installed code location may be an editable checkout
        # with a different .venv; it has no authority over either selection.
        workspace = Path.cwd()
        python_executable = sys.executable

        # Extract step number
        step_num = step_number_from_script_name(script_name)

        matrix_enabled = testing_matrix.get("enabled", False)
        target_folders: list[Any] = []
        from gnn.pipeline.step_registry import step_for_name

        step_metadata = step_for_name(script_name)
        matrix_folder_scope = (
            step_metadata is None
            or step_metadata.execution_scope not in {"run", "corpus"}
        )

        # Check global_steps: if a global step (0, 1, 2) is disabled, skip it entirely
        if matrix_enabled:
            global_steps = testing_matrix.get("global_steps", {})
            script_stem = script_name.replace(".py", "")
            if script_stem in global_steps and not global_steps[script_stem]:
                logger.info(
                    f"⏭️ Skipping {script_name}: disabled in testing_matrix.global_steps"
                )
                step_result["status"] = "SKIPPED"
                step_result["exit_code"] = 0
                step_result["stdout"] = (
                    f"Skipped by global_steps config (testing_matrix.global_steps.{script_stem}: false)\n"
                )
                return step_result

        # Only apply folder-matrix logic if enabled and the step is a processing step (>= 3)
        if matrix_enabled and step_num >= 3 and matrix_folder_scope:
            base_target_dir = args.target_dir
            if base_target_dir.exists() and base_target_dir.is_dir():
                folders_config = testing_matrix.get("folders", {})
                default_steps = testing_matrix.get("default_steps", [])

                # Check all subdirectories in the base target directory
                for item in sorted(base_target_dir.iterdir()):
                    if item.is_dir() and item.name != "archived_gnn_files":
                        # Determine allowed steps for this folder
                        allowed_steps = folders_config.get(item.name, default_steps)
                        if step_num in allowed_steps:
                            target_folders.append(item)

        from gnn.pipeline.step_timeouts import get_step_timeout
        from gnn.utils.arguments.arg_parsing import build_step_command_args
        from gnn.utils.pipeline_orchestration.execution_utils import (
            execute_command_streaming,
        )

        # Prepare environment
        _env = os.environ.copy()
        if run_id is not None:
            _env["GNN_RUN_ID"] = run_id
        _env.setdefault("PYTHONUNBUFFERED", "1")
        comprehensive_requested = bool(getattr(args, "comprehensive", False))
        step_timeout_seconds: float = get_step_timeout(
            script_name, comprehensive=comprehensive_requested
        )
        from gnn.pipeline.run_context import current_run_context

        context = current_run_context()
        if (
            matrix_enabled
            and step_num >= 3
            and matrix_folder_scope
            and not target_folders
        ):
            from gnn.parsers.common import get_supported_gnn_extensions
            from gnn.pipeline.run_context import selected_model_sources

            root_sources = selected_model_sources(
                args.target_dir,
                step_num,
                recursive=False,
                extensions=get_supported_gnn_extensions(),
            )
            if not root_sources:
                return {
                    **step_result,
                    "status": "SKIPPED",
                    "exit_code": 0,
                    "skip_reason": "no_selected_models",
                    "stdout": "No selected model sources; no work dispatched",
                }
        if context is not None:
            if step_num == 13:
                from gnn.pipeline.step_timeouts import resolve_step_timeout

                step_timeout_seconds = resolve_step_timeout(
                    script_name,
                    comprehensive=comprehensive_requested,
                    input_config=context.input_config,
                    llm_model_count=len(context.selected_models(13)),
                )
            step_timeout_seconds = context.bounded_timeout(step_timeout_seconds)
            if step_timeout_seconds <= 0:
                return {
                    **step_result,
                    "status": "FAILED",
                    "exit_code": -1,
                    "stop_reason": "total_timeout",
                    "stderr": "Pipeline total deadline expired",
                }

        logical_step_deadline = time.monotonic() + step_timeout_seconds
        result: dict[str, Any]

        if matrix_enabled and step_num >= 3 and matrix_folder_scope and target_folders:
            # MATRIX MODE: We found specific folders to run for this step
            if args.verbose:
                logger.info(
                    f"Testing matrix enabled. Running step {step_num} on {len(target_folders)} specific folders: {[f.name for f in target_folders]}"
                )

            combined_stdout = ""
            combined_stderr = ""
            worst_exit_code = 0
            folder_results = []

            for folder in target_folders:
                remaining = logical_step_deadline - time.monotonic()
                if remaining <= 0:
                    result = {
                        "status": "TIMEOUT",
                        "exit_code": -1,
                        "stderr": "Logical matrix step deadline expired",
                        "force_killed": False,
                    }
                    worst_exit_code = -1
                    break
                if args.verbose:
                    logger.info(f"  -> Executing for folder: {folder.name}")

                # Creating a modified args copy to point to the specific subfolder
                folder_args = copy(args)
                folder_args.target_dir = folder

                cmd = build_step_command_args(
                    script_name.replace(".py", ""),
                    folder_args,
                    python_executable,
                    script_path,
                )

                # We do not use print_stdout=True for every subfolder iteration to avoid extreme terminal spam,
                # but we will print if requested verbose globally
                if args.verbose:
                    logger.info(f"  -> CMD ACTUALLY IS: {' '.join(cmd)}")

                result = execute_command_streaming(
                    cmd,
                    cwd=workspace,
                    env=_env,
                    timeout=remaining,
                    print_stdout=args.verbose,
                    print_stderr=True,
                    capture_output=True,
                )

                combined_stdout += (
                    f"\n--- Output for {folder.name} ---\n{result.get('stdout', '')}\n"
                )
                if result.get("stderr"):
                    combined_stderr += f"\n--- Stderr for {folder.name} ---\n{result.get('stderr', '')}\n"

                exit_code = result.get("exit_code", -1)
                folder_results.append(
                    {
                        "folder": str(folder),
                        "status": result.get("status"),
                        "exit_code": exit_code,
                        **dict[str, Any](
                            (key, result[key])
                            for key in (
                                "containment",
                                "cleanup_verified",
                                "streams_drained",
                                "force_killed",
                            )
                            if key in result
                        ),
                    }
                )
                if exit_code != 0:
                    if exit_code == 2 and worst_exit_code == 0:
                        worst_exit_code = 2
                    elif exit_code != 2:
                        worst_exit_code = exit_code
                    logger.warning(
                        f"  -> Folder {folder.name} execution returned code {exit_code}"
                    )
                if result.get("status") == "TIMEOUT":
                    break

            end_memory = get_current_memory_usage()
            peak_memory = max(peak_memory, end_memory)

            step_result["stdout"] = combined_stdout
            step_result["stderr"] = combined_stderr
            step_result["exit_code"] = worst_exit_code
            step_result["memory_usage_mb"] = end_memory
            step_result["peak_memory_mb"] = peak_memory
            step_result["memory_delta_mb"] = end_memory - start_memory
            step_result["folder_results"] = folder_results
            step_result["unfinished_folders"] = [
                str(folder) for folder in target_folders[len(folder_results) :]
            ]

        else:
            # STANDARD MODE
            cmd = build_step_command_args(
                script_name.replace(".py", ""), args, python_executable, script_path
            )

            if args.verbose:
                logger.info(f"Executing command: {' '.join(cmd)}")

            result = execute_command_streaming(
                cmd,
                cwd=workspace,
                env=_env,
                timeout=step_timeout_seconds,
                print_stdout=True,
                print_stderr=True,
                capture_output=True,
            )

            end_memory = get_current_memory_usage()
            peak_memory = max(peak_memory, end_memory)

            step_result["stdout"] = result.get("stdout", "")
            step_result["stderr"] = result.get("stderr", "")
            step_result["exit_code"] = result.get("exit_code", -1)
            step_result["memory_usage_mb"] = end_memory
            step_result["peak_memory_mb"] = peak_memory
            step_result["memory_delta_mb"] = end_memory - start_memory

            if args.verbose:
                logger.info(
                    "Command completed with exit code: " + str(step_result["exit_code"])
                )

        # Determine status
        for key in ("containment", "cleanup_verified", "streams_drained"):
            if key in result:
                step_result[key] = result[key]
        if result.get("status") == "TIMEOUT":
            step_result["stop_reason"] = result.get("stop_reason") or (
                "total_timeout"
                if context and context.remaining_seconds() == 0
                else "step_timeout"
            )
            step_result["force_killed"] = result.get("force_killed", False)
        step_result["status"] = _status_from_step_exit_code(
            step_result["exit_code"], step_result["dependency_warnings"]
        )
        if step_result["status"] == "FAILED":
            # Respect the child process exit code to avoid masking failures
            # Log detailed failure information
            logger.error(
                f"Step {script_name} failed with exit code {step_result['exit_code']}"
            )
            if step_result["stderr"]:
                logger.error(
                    f"Error output: {step_result['stderr'][:500]}..."
                )  # Limit to first 500 chars
        elif step_result["exit_code"] == 2:
            logger.warning(f"Step {script_name} completed with warnings")

        # Steps determine their own output directories via get_output_dir_for_script

        # Add recovery status to result
        if not step_result.get("recoverable"):
            step_result["recoverable"] = False

        return step_result

    except Exception as e:
        logger.error(f"Exception in execute_pipeline_step for {script_name}: {e}")
        step_result["status"] = "FAILED"
        step_result["exit_code"] = -1
        step_result["stderr"] = str(e)
        return step_result


def parse_step_list(step_input: Any) -> List[int]:
    """Parse step input into integers, omitting tokens that are not steps.

    Strings, lists and tuples are accepted. A tuple used to be ignored, which
    dropped an entire selection. Booleans are omitted: ``bool`` is a subclass
    of ``int``, but ``True`` is not step 1 and ``False`` is not step 0.
    """
    if step_input is None:
        return []
    if isinstance(step_input, (list, tuple)):
        steps: list[int] = []
        for item in step_input:
            if isinstance(item, bool):
                continue
            if isinstance(item, int):
                steps.append(item)
            elif isinstance(item, str) and item.strip().isdigit():
                steps.append(int(item.strip()))
        return steps
    if isinstance(step_input, str):
        try:
            return [int(s.strip()) for s in step_input.split(",") if s.strip()]
        except ValueError:
            _module_logger.debug(
                "Could not parse step list '%s' as comma-separated integers", step_input
            )
            return []
    return []


def get_environment_info() -> Dict[str, Any]:
    """Get environment information."""
    info: dict[str, Any] = {
        "python_version": sys.version,
        "platform": sys.platform,
        "cpu_count": os.cpu_count(),
        "working_directory": str(Path.cwd()),
        "user": os.getenv("USER", "unknown"),
    }

    try:
        import psutil

        info["memory_total_gb"] = f"{psutil.virtual_memory().total / 1024**3:.1f}"
        info["disk_free_gb"] = f"{psutil.disk_usage('/').free / 1024**3:.1f}"
    except ImportError:
        info["memory_total_gb"] = "unavailable (psutil not installed)"
        info["disk_free_gb"] = "unavailable (psutil not installed)"

    return info


def validate_pipeline_summary(summary: dict, logger: Any) -> None:
    """
    Validate pipeline summary structure and data integrity.

    Args:
        summary: Pipeline summary dictionary to validate
        logger: Logger instance for validation messages
    """
    required_fields: list[Any] = [
        "start_time",
        "arguments",
        "steps",
        "end_time",
        "overall_status",
        "total_duration_seconds",
        "environment_info",
        "performance_summary",
    ]

    # Check required fields
    for field in required_fields:
        if field not in summary:
            logger.warning(f"Pipeline summary missing required field: {field}")
        elif summary[field] is None and field not in ["end_time"]:
            logger.warning(f"Pipeline summary field '{field}' is None")

    # Validate steps structure
    steps = summary.get("steps", [])
    if not isinstance(steps, list):
        logger.error("Pipeline summary 'steps' should be a list")
        return

    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            logger.error(f"Step {i} should be a dictionary")
            continue

        step_required: list[Any] = [
            "status",
            "step_number",
            "script_name",
            "description",
        ]
        for field in step_required:
            if field not in step:
                logger.warning(f"Step {i} missing required field: {field}")

        # Validate step status values
        if "status" in step:
            valid_statuses: list[Any] = [
                "SUCCESS",
                "SUCCESS_WITH_WARNINGS",
                "PARTIAL_SUCCESS",
                "FAILED",
                "TIMEOUT",
                "SKIPPED",
            ]
            if step["status"] not in valid_statuses:
                logger.warning(f"Step {i} has invalid status: {step['status']}")

        # Validate numeric fields
        numeric_fields: list[Any] = [
            "step_number",
            "exit_code",
            "retry_count",
            "duration_seconds",
            "memory_usage_mb",
            "peak_memory_mb",
            "memory_delta_mb",
        ]
        for field in numeric_fields:
            if field in step and not isinstance(step[field], (int, float)):
                logger.warning(
                    f"Step {i} field '{field}' should be numeric, got {type(step[field])}"
                )

    # Validate performance summary
    perf = summary.get("performance_summary", {})
    if not isinstance(perf, dict):
        logger.error("Performance summary should be a dictionary")
        return

    # Validate numeric fields
    numeric_fields = [
        "peak_memory_mb",
        "total_steps",
        "failed_steps",
        "critical_failures",
        "successful_steps",
        "warnings",
    ]
    for field in numeric_fields:
        if field in perf:
            if not isinstance(perf[field], (int, float)):
                logger.warning(
                    f"Performance summary field '{field}' should be numeric, got {type(perf[field])}"
                )

    # Validate overall status
    if "overall_status" in summary:
        valid_statuses = [
            "SUCCESS",
            "SUCCESS_WITH_WARNINGS",
            "PARTIAL_SUCCESS",
            "FAILED",
        ]
        if summary["overall_status"] not in valid_statuses:
            logger.warning(f"Invalid overall status: {summary['overall_status']}")

    # Validate timing consistency
    if (
        "start_time" in summary
        and "end_time" in summary
        and "total_duration_seconds" in summary
    ):
        try:
            start_dt = datetime.fromisoformat(summary["start_time"])
            end_dt = datetime.fromisoformat(summary["end_time"])
            calculated_duration = (end_dt - start_dt).total_seconds()
            reported_duration = summary["total_duration_seconds"]

            # Allow for small timing differences due to processing
            if abs(calculated_duration - reported_duration) > 1.0:
                logger.warning(
                    f"Timing inconsistency: calculated {calculated_duration:.2f}s vs reported {reported_duration:.2f}s"
                )
        except (ValueError, TypeError) as e:
            logger.warning(f"Could not validate timing: {e}")


# ---------------------------------------------------------------------------
# PIPELINE_REPORT.md rendering (moved from gnn.report.pipeline_report; the
# Markdown output is byte-identical and that module is now a facade).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineReportContext:
    """Resolved inputs used by each report section."""

    output_dir: Path
    summary_path: Path
    summary: Dict[str, Any]
    step_dirs: List[Path]
    step_stats: Dict[str, Dict[str, Any]]
    mode: Literal["final", "preliminary"]
    evidence: ReportEvidence | None = None
    step_files: Dict[Path, List[Path]] | None = None


def generate_pipeline_report(
    output_dir: Path,
    summary_path: Optional[Path] = None,
    *,
    mode: Literal["final", "preliminary"] = "final",
) -> str:
    """
    Generate a comprehensive Markdown report from pipeline results.

    Args:
        output_dir: Root output directory containing per-step subdirectories.
        summary_path: Path to pipeline_execution_summary.json.
                      Defaults to output_dir/pipeline_execution_summary.json.
        mode: Use "preliminary" while step 23 is running, or "final" after the
              completed pipeline summary has been written.

    Returns:
        Markdown string for PIPELINE_REPORT.md.
    """
    context = _build_report_context(output_dir, summary_path, mode)

    # Build report sections
    sections: list[Any] = [
        _section_header(context.summary),
        f"**{context.evidence.description}**" if context.evidence is not None else "",
        _section_step_status(
            context.summary,
            context.step_stats,
            mode=context.mode,
        ),
        _section_timing(context.summary),
        _section_artifacts(context.step_dirs, step_files=context.step_files),
        _section_statistics(
            context.output_dir,
            step_files=context.step_files,
            include_cache_stats=context.evidence is None
            or context.evidence.files is None,
        ),
        _section_errors(context.summary, context.step_stats),
    ]

    report = "\n\n---\n\n".join(s for s in sections if s)
    _report_logger.info(f"📄 Pipeline report generated ({len(report)} chars)")
    return report


def _build_report_context(
    output_dir: Path,
    summary_path: Optional[Path],
    mode: Literal["final", "preliminary"],
) -> PipelineReportContext:
    """Resolve report inputs once so section renderers stay side-effect free."""
    resolved_output_dir = Path(output_dir)
    resolved_summary_path = (
        summary_path
        or resolved_output_dir
        / "00_pipeline_summary"
        / "pipeline_execution_summary.json"
    )
    from gnn.pipeline.run_context import current_run_context

    context = current_run_context()
    if (
        context is not None
        and resolved_output_dir.resolve() != Path(context.output_root).resolve()
    ):
        raise ValueError("Pipeline report output differs from invocation output root")
    if context is not None and mode == "preliminary":
        resolved_summary_path = (
            resolved_output_dir / "00_pipeline_summary" / "current_summary.json"
        )
        evidence = load_report_evidence(
            resolved_output_dir,
            (resolved_summary_path,),
            active_run_id=context.run_id,
        )
    else:
        candidates: tuple[Path, ...] = (resolved_summary_path,)
        if resolved_summary_path.parent.name != "00_pipeline_summary":
            candidates += (
                resolved_summary_path.parent
                / "00_pipeline_summary"
                / resolved_summary_path.name,
            )
        evidence = load_report_evidence(resolved_output_dir, candidates)
    if context is not None and evidence.summary.get("run_id") != context.run_id:
        raise ValueError("Pipeline report summary belongs to a different run")
    step_files = _report_step_files(resolved_output_dir, evidence.files)
    return PipelineReportContext(
        output_dir=resolved_output_dir,
        summary_path=resolved_summary_path,
        summary=evidence.summary,
        step_dirs=list(step_files),
        step_stats=_collect_step_stats(list(step_files), step_files=step_files),
        mode=mode,
        evidence=evidence,
        step_files=step_files,
    )


def _load_summary(path: Path) -> Dict[str, Any]:
    """Load pipeline_execution_summary.json, returning empty dict on failure."""
    # Check the provided path first, then fall back to 00_pipeline_summary subdir
    candidates: list[Any] = [path]
    if path.parent.name != "00_pipeline_summary":
        candidates.append(path.parent / "00_pipeline_summary" / path.name)

    for candidate in candidates:
        if candidate.exists():
            try:
                with open(candidate) as f:
                    return cast("dict[str, Any]", json.load(f))
            except (json.JSONDecodeError, OSError) as e:
                _report_logger.warning(f"Could not load summary from {candidate}: {e}")
    return {}


def _discover_step_dirs(output_dir: Path) -> List[Path]:
    """Find all step output directories (e.g. 3_gnn_output, 7_export_output)."""
    dirs = sorted(
        d
        for d in output_dir.iterdir()
        if d.is_dir() and d.name[0].isdigit() and "_output" in d.name
    )
    return dirs


def _report_step_files(
    output_dir: Path, files: frozenset[Path] | None
) -> Dict[Path, List[Path]]:
    """Group admitted files, scanning directories only for historical reports."""
    if files is None:
        return {
            directory: current_artifact_files(directory)
            for directory in _discover_step_dirs(output_dir)
        }
    grouped: Dict[Path, List[Path]] = {}
    for path in sorted(files):
        parts = path.relative_to(output_dir).parts
        if len(parts) > 1 and parts[0][0].isdigit() and "_output" in parts[0]:
            grouped.setdefault(output_dir / parts[0], []).append(path)
    return grouped


def _collect_step_stats(
    step_dirs: List[Path], *, step_files: Dict[Path, List[Path]] | None = None
) -> Dict[str, Dict[str, Any]]:
    """Collect basic stats from each step output directory."""
    stats = {}
    for directory in step_dirs:
        files = (
            current_artifact_files(directory)
            if step_files is None
            else step_files[directory]
        )
        candidates = (
            directory / "results.json",
            directory / f"{directory.name.removesuffix('_output')}_results.json",
        )
        result = next((path for path in candidates if path in files), None)
        if result is None:
            result = next(
                (
                    path
                    for path in files
                    if path.parent == directory and path.match("*results*.json")
                ),
                None,
            )
        stats[directory.name] = {
            "file_count": len(files),
            "total_size_kb": round(
                sum(path.stat().st_size for path in files) / 1024, 1
            ),
            "results_json": result,
        }
    return stats


def _section_header(summary: Dict[str, Any]) -> str:
    """Generate the report header section."""
    timestamp = (
        summary.get("end_time")
        or summary.get("start_time")
        or summary.get("timestamp")
        or "unavailable"
    )
    total_duration = summary.get(
        "total_duration_seconds", summary.get("total_duration", "N/A")
    )
    if isinstance(total_duration, (int, float)):
        total_duration = f"{total_duration:.1f}"

    # Support both boolean 'success' and string 'overall_status' keys.
    overall_status = summary.get("overall_status", None)
    success = summary.get("success", None)
    if overall_status:
        status_text = str(overall_status).upper()
        is_success = status_text == "SUCCESS"
        is_warning = "WARN" in status_text or status_text == "PARTIAL_SUCCESS"
        is_failed = status_text in ("FAILED", "FAILURE")
    elif success is not None:
        is_success = success is True
        is_warning = False
        is_failed = success is False
        status_text = "SUCCESS" if is_success else "FAILED"
    else:
        is_success = False
        is_warning = False
        is_failed = False
        status_text = "UNKNOWN"

    status_emoji = (
        "🟢" if is_success else "🟡" if is_warning else "🔴" if is_failed else "⚪"
    )

    return f"""# Pipeline Execution Report

{status_emoji} **Status**: {status_text}
📅 **Evidence As Of**: {timestamp}
⏱️ **Total Duration**: {total_duration}s
🔧 **Generated by**: `src/report/pipeline_report.py`"""


def _section_step_status(
    summary: Dict[str, Any],
    step_stats: Dict[str, Dict[str, Any]],
    *,
    mode: Literal["final", "preliminary"] = "final",
) -> str:
    """Generate step status table."""
    lines: list[Any] = ["## Step Status"]

    steps = summary.get("steps", [])
    if steps:
        lines.append("")
        lines.append("| # | Step | Status | Duration (s) | Files | Size (KB) |")
        lines.append("|---|------|--------|-------------|-------|-----------|")
        for step in steps:
            name = step.get("description", step.get("name", "unknown"))
            status = step.get("status", "?")
            duration = step.get("duration_seconds", "—")
            if isinstance(duration, float):
                duration = f"{duration:.1f}"
            # Derive output dir name from script_name (e.g. "3_gnn.py" → "3_gnn_output")
            output_dir_name = step.get("output_dir", "")
            if not output_dir_name:
                script_name = step.get("script_name", "")
                if script_name:
                    output_dir_name = script_name.replace(".py", "_output")
            st = step_stats.get(output_dir_name, {})
            files = st.get("file_count", "—")
            size = st.get("total_size_kb", "—")
            step_num = step.get("step_number", step.get("step_num", "?"))
            emoji = (
                "✅"
                if status in ("SUCCESS", "success")
                else "⏭️"
                if status == "SKIPPED"
                else "⚠️"
                if "warn" in str(status).lower()
                else "❌"
            )
            if status == "SKIPPED" and (reason := step.get("skip_reason")):
                reason_text = str(reason).replace("|", "\\|").replace("\n", " ")
                status = f"{status} ({reason_text})"
            lines.append(
                f"| {step_num} | {name} | {emoji} {status} | {duration} | {files} | {size} |"
            )

        if mode == "preliminary":
            # Step 23 can only see a partial summary while it is running. Add
            # explicit in-flight rows there, but never in the final report.
            recorded_scripts = {s.get("script_name", "") for s in steps}
            self_referencing_steps: list[Any] = [
                ("23_report.py", "Comprehensive analysis report generation"),
                (
                    "24_intelligent_analysis.py",
                    "AI-powered pipeline analysis and executive reports",
                ),
            ]
            for script_name, desc in self_referencing_steps:
                if script_name not in recorded_scripts:
                    output_dir_name = script_name.replace(".py", "_output")
                    st = step_stats.get(output_dir_name, {})
                    files = st.get("file_count", "—")
                    size = st.get("total_size_kb", "—")
                    step_num = int(script_name.split("_")[0]) + 1
                    lines.append(
                        f"| {step_num} | {desc} | 🔄 IN PROGRESS | — | {files} | {size} |"
                    )

    elif step_stats:
        lines.append("")
        lines.append("| Step Output | Files | Size (KB) |")
        lines.append("|-------------|-------|-----------|")
        for dir_name, st in sorted(step_stats.items()):
            lines.append(
                f"| `{dir_name}` | {st['file_count']} | {st['total_size_kb']} |"
            )
    else:
        lines.append("\n*No step results available.*")

    return "\n".join(lines)


def _section_timing(summary: Dict[str, Any]) -> str:
    """Generate timing breakdown section."""
    steps = summary.get("steps", [])
    if not steps:
        return ""

    total = summary.get("total_duration_seconds", summary.get("total_duration", 0))
    lines: list[Any] = ["## Timing Breakdown"]

    # Sort by duration descending
    sorted_steps = sorted(
        steps, key=lambda s: s.get("duration_seconds", 0), reverse=True
    )

    lines.append("")
    lines.append("| Step | Duration (s) | % of Total |")
    lines.append("|------|-------------|-----------|")
    for step in sorted_steps:
        dur = step.get("duration_seconds", 0)
        pct = (dur / total * 100) if total > 0 else 0
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        name = step.get("description", step.get("name", "?"))
        lines.append(f"| {name} | {dur:.1f} | {bar} {pct:.0f}% |")

    return "\n".join(lines)


def _section_artifacts(
    step_dirs: List[Path], *, step_files: Dict[Path, List[Path]] | None = None
) -> str:
    """Generate artifact inventory section."""
    lines: list[Any] = ["## Artifact Inventory"]
    lines.append("")

    if not step_dirs:
        lines.append("*No artifacts discovered.*")
        return "\n".join(lines)

    total_files = 0
    total_size = 0
    for d in step_dirs:
        file_items = current_artifact_files(d) if step_files is None else step_files[d]
        count = len(file_items)
        size = sum(f.stat().st_size for f in file_items)
        total_files += count
        total_size += size

        # Show notable files (JSON results, reports)
        notable = [
            f.name for f in file_items if f.suffix in (".json", ".md", ".html", ".svg")
        ][:5]
        notable_str = ", ".join(f"`{n}`" for n in notable) if notable else "—"
        lines.append(
            f"- **`{d.name}`**: {count} files ({size / 1024:.1f} KB) — {notable_str}"
        )

    lines.append(f"\n**Total**: {total_files} files ({total_size / 1024:.1f} KB)")
    return "\n".join(lines)


def _section_statistics(
    output_dir: Path,
    *,
    step_files: Dict[Path, List[Path]] | None = None,
    include_cache_stats: bool = True,
) -> str:
    """Pull model/parse statistics from GNN step outputs."""
    lines: list[Any] = ["## Pipeline Statistics"]
    stats: dict[Any, Any] = {}

    # GNN parse results
    if step_files is None:
        step_files = _report_step_files(output_dir, None)
    gnn_directory = output_dir / "3_gnn_output"
    gnn_results = gnn_directory / "gnn_results.json"
    if gnn_results in step_files.get(gnn_directory, []):
        try:
            with open(gnn_results) as f:
                data = json.load(f)
            stats["Files parsed"] = data.get("total_files", "?")
            stats["Models discovered"] = data.get(
                "total_models", data.get("files_parsed", "?")
            )
            stats["Sections extracted"] = sum(
                len(fi.get("sections", []))
                for fi in data.get("file_results", data.get("results", []))
                if isinstance(fi, dict)
            )
        except (json.JSONDecodeError, OSError) as e:
            _report_logger.debug(
                "Could not load GNN results from %s: %s", gnn_results, e
            )

    # Export results
    export_dir = output_dir / "7_export_output"
    if export_dir in step_files:
        stats["Export artifacts"] = len(step_files[export_dir])

    # LLM cache stats
    cache_dir = output_dir / ".cache"
    if include_cache_stats and cache_dir.exists():
        stats["LLM cache entries"] = len(list(cache_dir.glob("*.json")))

    if not stats:
        return ""

    lines.append("")
    for k, v in stats.items():
        lines.append(f"- **{k}**: {v}")

    return "\n".join(lines)


def _section_errors(
    summary: Dict[str, Any],
    step_stats: Dict[str, Dict[str, Any]],
) -> str:
    """Generate error summary section."""
    errors = list(summary.get("errors", []))
    if summary.get("error"):
        errors.append({"step": "Pipeline", "error": summary["error"]})
    for step in summary.get("steps", []):
        if step.get("status") in ("FAILED", "TIMEOUT"):
            errors.append(
                {
                    "step": step.get("script_name", "?"),
                    "error": step.get("error")
                    or step.get("stderr")
                    or step.get("stop_reason")
                    or "Step failed without an error message",
                }
            )
    auth_errors = summary.get("auth_errors", [])

    if not errors and not auth_errors:
        return "## Errors\n\n✅ No errors recorded."

    lines: list[Any] = ["## Errors"]
    lines.append("")

    for err in errors:
        if isinstance(err, dict):
            lines.append(
                f"- ❌ **{err.get('step', '?')}**: {err.get('error', str(err))}"
            )
        else:
            lines.append(f"- ❌ {err}")

    for ae in auth_errors:
        if isinstance(ae, dict):
            lines.append(
                f"- 🔑 Auth failure: **{ae.get('provider', '?')}** — {ae.get('error', '')[:100]}"
            )

    return "\n".join(lines)


# All pipeline utility functions have been moved to appropriate utils modules:
# - validate_step_prerequisites, validate_pipeline_step_sequence → pipeline/step_prerequisites.py
# - get_current_memory_usage → utils/runtime_safety/resource_manager.py
# - attempt_step_recovery and recovery functions → utils/errors/error_recovery.py
# - generate_pipeline_health_report → utils/pipeline_orchestration/pipeline_monitor.py


def _finish_autonomous_run(
    args: PipelineArguments,
    pipeline_summary: dict[str, Any],
    report: dict[str, Any],
    logger: logging.Logger,
) -> int:
    """Close an ``--autonomous`` run with a final status and summary.

    The proposal loop runs no pipeline steps, so the summary is finalized
    here with SUCCESS (exit 0). Finding no candidates is recorded as a
    summary warning but keeps SUCCESS and exit 0, as
    tests/pipeline/test_run_identity.py pins. The final summary replaces the RUNNING snapshot in
    ``pipeline_execution_summary.json``, ``current_summary.json`` and
    ``preliminary_summary.json``.
    """
    from gnn.pipeline._io import atomic_write_text

    candidate_count = int(report.get("candidate_count", 0) or 0)
    logger.info(
        "Autonomous proposal loop wrote %d candidate(s) under %s/autonomous",
        candidate_count,
        args.output_dir,
    )
    _finalize_pipeline_summary(pipeline_summary)
    pipeline_summary["autonomous"] = {"candidate_count": candidate_count}
    if candidate_count == 0:
        pipeline_summary.setdefault("warnings", []).append(
            "Autonomous proposal loop found no candidate models"
        )
        logger.warning("Autonomous proposal loop found no candidate models")
    summary_path = _pipeline_summary_path(args.output_dir)
    text = json.dumps(pipeline_summary, indent=4, default=str)
    for path in (
        summary_path,
        summary_path.with_name("current_summary.json"),
        summary_path.with_name("preliminary_summary.json"),
    ):
        atomic_write_text(path, text)
    return _pipeline_exit_code(pipeline_summary["overall_status"])
