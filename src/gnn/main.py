#!/usr/bin/env python3
"""
GNN Processing Pipeline

This script orchestrates the 25-step GNN processing pipeline (steps 0-24).
The pipeline transforms GNN specifications into executable simulations, visualizations,
and advanced representations including audio sonification.

The orchestrator implementation lives in :mod:`gnn.pipeline.orchestrator` so
``gnn.pipeline`` never imports ``gnn.main``. This module remains the stable
CLI, ``python -m gnn.main``, and public Python entrypoint and registers itself
with :mod:`gnn.pipeline._main_hooks` so existing callers and tests that patch
``gnn.main.<name>`` keep working unchanged.

For complete usage information, see:
- AGENTS.md: Repository conventions and the command of record
- README.md: Project overview and quick start
- docs/pipeline/README.md: Detailed pipeline documentation
- src/gnn/README.md: Module and pipeline safety documentation
"""

import sys

if globals().get("__package__") is None and not sys.flags.safe_path:
    sys.path.pop(0)  # Keep adjacent gnn/types from shadowing stdlib types.

import logging
import os
from pathlib import Path

_module_logger = logging.getLogger(__name__)

# Detect project root and ensure we're working from there
SCRIPT_DIR = Path(__file__).parent  # src/gnn/
PROJECT_ROOT = SCRIPT_DIR.parent.parent  # project root (two levels up from src/gnn/)

# Script-entry side effects live inside the ``__main__`` guard below so that
# ``import gnn.main`` stays side-effect free. A direct repository script gets
# src/ on sys.path and anchors relative defaults to its checkout. Package
# module execution and installed scripts retain the caller's working directory
# so input/config.yaml and relative input/output paths belong to that caller.
if __name__ == "__main__":
    _src_dir = str(SCRIPT_DIR.parent)
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)
    if (
        not __package__
        and (PROJECT_ROOT / "pyproject.toml").is_file()
        and Path.cwd() != PROJECT_ROOT
    ):
        os.chdir(PROJECT_ROOT)
        logging.getLogger(__name__).info(
            f"Changed working directory to project root: {PROJECT_ROOT}"
        )

from gnn.pipeline._main_hooks import register_main_module  # noqa: E402
from gnn.pipeline.orchestrator import (  # noqa: E402, F401
    CRITICAL_SCRIPTS,
    PIPELINE_STEPS,
    STRUCTURED_LOGGING_AVAILABLE,
    PipelineStep,
    RunSession,
    StepSelection,
    _admit_configured_worker_limits,
    _build_main_args,
    _consolidated_step_selected,
    _create_pipeline_visual_logger,
    _execute_pipeline_iteration,
    _execute_selected_step,
    _execute_timed_selected_step,
    _fail_pipeline_startup,
    _finalize_pipeline_summary,
    _finish_autonomous_run,
    _handle_pipeline_failure,
    _initialize_pipeline_summary,
    _load_pipeline_config,
    _log_backend_versions,
    _log_pipeline_step_start,
    _pipeline_exit_code,
    _pipeline_summary_path,
    _preflight_config_gate,
    _prepare_pipeline_context,
    _print_pipeline_completion,
    _read_input_config,
    _record_step_result,
    _run_environment_lock,
    _run_pipeline,
    _save_minimal_pipeline_summary,
    _setup_pipeline_logger,
    _start_pipeline_run,
    _status_from_step_exit_code,
    _step_has_actionable_warning,
    _update_performance_summary,
    _write_final_pipeline_report,
    _write_performance_dashboard,
    _write_pipeline_summary_outputs,
    _write_preliminary_pipeline_summary,
    close_run_session_guarded,
    execute_pipeline_step,
    get_environment_info,
    main,
    mark_units_running_guarded,
    open_run_session_guarded,
    parse_step_list,
    parse_step_list_strict,
    record_step_result_guarded,
    resolve_steps_to_execute,
    select_pipeline_steps,
    step_number_from_script_name,
    validate_pipeline_summary,
)

register_main_module(sys.modules[__name__])


if __name__ == "__main__":
    raise SystemExit(main())
