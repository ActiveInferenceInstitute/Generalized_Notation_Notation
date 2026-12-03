"""Provides helper functions: export_gnn_files.

Public functions: export_gnn_files
"""

import logging
from pathlib import Path
from typing import Any

from gnn.pipeline import get_output_dir_for_script
from gnn.utils import log_step_error, log_step_start, log_step_success, log_step_warning

# The Markdown section reader and the single export writer family
try:
    from .format_exporters import (
        _gnn_model_to_dict,
        export_to_gexf,
        export_to_graphml,
        export_to_xml_gnn,
    )
    from .formatters import (
        HAS_NETWORKX,
        export_to_json_adjacency_list,
        export_to_json_gnn,
        export_to_plaintext_dsl,
        export_to_plaintext_summary,
        export_to_python_pickle,
    )

    FORMAT_EXPORTERS_LOADED = True
except ImportError:
    FORMAT_EXPORTERS_LOADED = False


def _writer_success(result: Any) -> bool:
    """Normalize a writer result to a plain success flag.

    The :mod:`export.formatters` writers return a bare ``bool``; the
    ``(ok, message)`` entry points in :mod:`export.format_exporters` return a
    tuple. Treat a tuple whose first element is truthy as success, so a
    ``(False, message)`` result is never logged as a successful export.
    """
    if isinstance(result, tuple):
        return bool(result[0]) if result else False
    return bool(result)


def _writer_error(result: Any) -> str:
    """Extract the error message from an ``(ok, message)`` result, else ``""``."""
    if isinstance(result, tuple) and len(result) > 1:
        return str(result[1])
    return ""


def export_gnn_files(
    target_dir: Path,
    output_dir: Path,
    logger: logging.Logger,
    recursive: bool = False,
    verbose: bool = False,
    **kwargs: Any,
) -> bool:
    """
    Export GNN files to multiple formats.

    Args:
        target_dir: Directory containing GNN files to export
        output_dir: Output directory for results
        logger: Logger instance for this step
        recursive: Whether to process files recursively
        verbose: Whether to enable verbose logging
        **kwargs: Additional export options

    Returns:
        True if export succeeded, False otherwise
    """
    log_step_start(logger, f"Exporting GNN files from: {target_dir}")

    if not FORMAT_EXPORTERS_LOADED:
        log_step_error(logger, "Format exporters not available")
        return False

    # Use centralized output directory configuration
    export_output_dir = get_output_dir_for_script("7_export.py", output_dir)
    export_output_dir.mkdir(parents=True, exist_ok=True)

    # Find GNN files
    pattern = "**/*.md" if recursive else "*.md"
    gnn_files = list(target_dir.glob(pattern))

    if not gnn_files:
        log_step_warning(logger, f"No GNN files found in {target_dir}")
        return True

    logger.info(f"Found {len(gnn_files)} GNN files to export")

    success_count = 0
    total_files = len(gnn_files)

    # Per-format writer dispatch table: (label, writer, path_template, needs_networkx).
    # Writers come from the single formatters family; _writer_success also accepts
    # an (ok, message) result. Only the adjacency list needs NetworkX. Pickle output
    # uses .pickle, because .pkl is Apple's PKL language, which GNN also reads.
    writer_table: list[tuple[str, Any, str, bool]] = [
        ("JSON", export_to_json_gnn, "{stem}.json", False),
        ("XML", export_to_xml_gnn, "{stem}.xml", False),
        ("Summary", export_to_plaintext_summary, "{stem}_summary.txt", False),
        ("DSL", export_to_plaintext_dsl, "{stem}_dsl.txt", False),
        ("GEXF", export_to_gexf, "{stem}.gexf", False),
        ("GraphML", export_to_graphml, "{stem}.graphml", False),
        ("Adjacency", export_to_json_adjacency_list, "{stem}_adjacency.json", True),
        ("Pickle", export_to_python_pickle, "{stem}.pickle", False),
    ]

    for gnn_file in gnn_files:
        try:
            logger.debug(f"Processing file: {gnn_file}")

            # Parse GNN file to dictionary
            gnn_dict = _gnn_model_to_dict(str(gnn_file))

            # Create file-specific output directory
            file_output_dir = export_output_dir / gnn_file.stem
            file_output_dir.mkdir(parents=True, exist_ok=True)

            export_success = True
            export_errors: list[str] = []
            for label, writer, template, needs_nx in writer_table:
                if needs_nx and not HAS_NETWORKX:
                    continue
                out_path = template.format(stem=gnn_file.stem)
                out_target = file_output_dir / out_path
                try:
                    result = writer(gnn_dict, out_target)
                except Exception as e:  # defensive: writers shouldn't raise
                    export_success = False
                    export_errors.append(f"{label}: {e}")
                    continue
                if not _writer_success(result):
                    export_success = False
                    msg = _writer_error(result)
                    export_errors.append(
                        f"{label}: {msg}" if msg else f"{label}: writer returned False"
                    )

            if export_success:
                success_count += 1
                logger.debug(f"Successfully exported {gnn_file.name}")
            else:
                log_step_warning(
                    logger,
                    f"Some exports failed for {gnn_file.name}: {'; '.join(export_errors)}",
                )

        except Exception as e:
            log_step_error(logger, f"Failed to export {gnn_file}: {e}")

    # Log summary
    logger.info(
        f"Export completed: {success_count}/{total_files} files exported successfully"
    )

    if success_count == total_files:
        log_step_success(logger, "All GNN files exported successfully")
        return True
    elif success_count > 0:
        log_step_warning(
            logger, f"Partial success: {success_count}/{total_files} files exported"
        )
        return False
    else:
        log_step_error(logger, "No files were exported successfully")
        return False
