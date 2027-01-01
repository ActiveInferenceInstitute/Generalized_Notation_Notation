"""Summary output writers (dashboard HTML, final report, recovery JSON)."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any


def _write_performance_dashboard(
    summary_path: Path,
    pipeline_summary: dict[str, Any],
    logger: logging.Logger,
    *,
    template_path: Path | None = None,
) -> None:
    """Render the D3 performance dashboard when the template is available."""
    try:
        tpl = template_path or (
            Path(__file__).parent / "performance_dashboard.template.html"
        )
        if tpl.exists():
            template_content = tpl.read_text()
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
    *,
    report_generator: Callable[..., str] | None = None,
) -> None:
    """Regenerate the final pipeline report from the final summary."""
    try:
        from gnn.pipeline._io import atomic_write_text

        generator = report_generator
        if generator is None:
            from gnn.pipeline.summary_wiring import generate_pipeline_report

            generator = generate_pipeline_report
        report_path = output_dir / "PIPELINE_REPORT.md"
        atomic_write_text(
            report_path,
            generator(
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
