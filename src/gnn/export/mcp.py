"""
MCP integration for the export module.

Exposes GNN export tools: multi-format export, format listing,
single-file export, and export validation through MCP.
"""

import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

from gnn.utils.mcp.dispatch import run_pipeline_step_mcp, run_tool_envelope

from . import get_supported_formats, process_export, validate_export_format
from .processor import _process_export
from .registry import DEFAULT_PIPELINE_FORMATS


def process_export_mcp(
    target_directory: str, output_directory: str, verbose: bool = False
) -> Dict[str, Any]:
    """
    Export GNN models in a directory to the default Step 7 formats.

    Args:
        target_directory: Directory containing GNN files to export
        output_directory: Directory to write exported files
        verbose: Enable verbose logging

    Returns:
        Dictionary with success status and export summary.
    """
    return run_pipeline_step_mcp(
        process_export,
        wrapper_name="process_export_mcp",
        logger=logger,
        target_directory=target_directory,
        output_directory=output_directory,
        verbose=verbose,
        label="Export",
    )


def list_export_formats_mcp() -> Dict[str, Any]:
    """Return the names in the active export registry."""
    return run_tool_envelope(
        lambda: {"success": True, "formats": get_supported_formats()},
        wrapper_name="list_export_formats_mcp",
        logger=logger,
    )


def validate_export_format_mcp(format_name: str) -> Dict[str, Any]:
    """
    Check whether a given export format is supported.

    Args:
        format_name: Name of the format to validate (e.g. 'json', 'julia')

    Returns:
        Dictionary with is_valid flag and supporting information.
    """

    def _build() -> Dict[str, Any]:
        is_valid = validate_export_format(format_name)
        return {
            "success": True,
            "format": format_name,
            "is_valid": is_valid,
            "message": f"Format '{format_name}' is {'supported' if is_valid else 'not supported'}",
        }

    return run_tool_envelope(
        _build,
        wrapper_name="validate_export_format_mcp",
        logger=logger,
    )


def export_single_file_mcp(
    gnn_file_path: str, output_directory: str, formats: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Export a single GNN file to one or more target formats.

    Args:
        gnn_file_path:    Path to the GNN source file
        output_directory: Directory to write exported outputs
        formats:          List of target formats; defaults to the five Step 7 formats

    Returns:
        Dictionary with success status and paths of generated export files.
    """

    def _build() -> Dict[str, Any]:
        from gnn.pipeline.config import get_output_dir_for_script
        from gnn.processing.multi_format_processor import process_gnn_multi_format

        gnn_path = Path(gnn_file_path)
        if not gnn_path.is_file():
            return {"success": False, "error": f"GNN file not found: {gnn_file_path}"}

        requested = list(DEFAULT_PIPELINE_FORMATS) if formats is None else list(formats)
        if not requested:
            return {"success": False, "error": "Provide at least one export format"}
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            tmp_in = scratch / "input"
            tmp_in.mkdir()
            staged_source = tmp_in / gnn_path.name
            shutil.copy2(gnn_path, staged_source)
            if not process_gnn_multi_format(
                tmp_in, scratch, logger, recursive=False, serialize_preset="minimal"
            ):
                return {"success": False, "error": f"GNN parsing failed: {gnn_path}"}
            parse_dir = get_output_dir_for_script("3_gnn.py", scratch)
            parse_receipt = json.loads(
                (parse_dir / "gnn_processing_results.json").read_text(encoding="utf-8")
            )
            records = parse_receipt["processed_files"]
            if len(records) != 1 or Path(records[0]["file_path"]) != staged_source:
                raise ValueError("Step 3 did not parse the requested staged source")
            success, receipt = _process_export(
                target_dir=tmp_in,
                output_dir=Path(output_directory),
                formats=requested,
                parsed_model={"results": parse_receipt},
            )

        if receipt is None:
            return {
                "success": False,
                "error": "Export failed before producing a Step 7 receipt",
            }
        row = receipt["files_exported"][0]
        exports = row["exports"]
        response = {
            "success": success,
            "gnn_file": str(gnn_path),
            "output_directory": str(Path(output_directory)),
            "output_files": [
                result["export_file"]
                for result in exports.values()
                if result["success"]
            ],
            "formats_requested": requested,
            "exports": exports,
        }
        if not success:
            response["error"] = (
                row.get("error")
                or "; ".join(
                    result["error"]
                    for result in exports.values()
                    if not result["success"]
                )
                or "Export failed"
            )
        return response

    return run_tool_envelope(
        _build, wrapper_name="export_single_file_mcp", logger=logger
    )


# ── MCP Registration ────────────────────────────────────────────────────────


def register_tools(mcp_instance: Any) -> None:
    """Register export tools with the MCP server."""

    mcp_instance.register_tool(
        "process_export",
        process_export_mcp,
        {
            "type": "object",
            "properties": {
                "target_directory": {
                    "type": "string",
                    "description": "Directory with GNN files to export",
                },
                "output_directory": {
                    "type": "string",
                    "description": "Directory for exported files",
                },
                "verbose": {"type": "boolean", "default": False},
            },
            "required": ["target_directory", "output_directory"],
        },
        "Export parsed GNN models to JSON, XML, GraphML, GEXF, and pickle.",
        module=__package__,
        category="export",
    )

    mcp_instance.register_tool(
        "list_export_formats",
        list_export_formats_mcp,
        {},
        "List the registered GNN export format names.",
        module=__package__,
        category="export",
    )

    mcp_instance.register_tool(
        "validate_export_format",
        validate_export_format_mcp,
        {
            "type": "object",
            "properties": {
                "format_name": {
                    "type": "string",
                    "description": "Export format name to validate",
                },
            },
            "required": ["format_name"],
        },
        "Check whether a given export format is supported.",
        module=__package__,
        category="export",
    )

    mcp_instance.register_tool(
        "export_single_gnn_file",
        export_single_file_mcp,
        {
            "type": "object",
            "properties": {
                "gnn_file_path": {
                    "type": "string",
                    "description": "Path to the GNN source file",
                },
                "output_directory": {
                    "type": "string",
                    "description": "Output directory",
                },
                "formats": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Target formats. Omit for the five Step 7 defaults.",
                },
            },
            "required": ["gnn_file_path", "output_directory"],
        },
        "Export a single GNN file to one or more target formats.",
        module=__package__,
        category="export",
    )

    logger.info("export module MCP tools registered (5 domain tools).")
