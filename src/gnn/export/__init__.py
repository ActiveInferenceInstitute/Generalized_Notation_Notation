"""
Export module for GNN Processing Pipeline.

This module provides multi-format export capabilities for GNN files.
"""

from typing import Any

from gnn import __version__

# ``HAS_NETWORKX`` reports whether the optional ``networkx`` dependency
# imported in the writer module; only the JSON adjacency list needs it.
from .formatters import (
    HAS_NETWORKX,
    export_to_gexf,
    export_to_graphml,
    export_to_json,
    export_to_json_adjacency_list,
    export_to_json_gnn,
    export_to_pickle,
    export_to_plaintext_dsl,
    export_to_plaintext_summary,
    export_to_python_pickle,
    export_to_xml,
    export_to_xml_gnn,
)
from .processor import (
    _gnn_model_to_dict,
    export_gnn_model,
    export_model,
    export_single_gnn_file,
    generate_exports,
    parse_gnn_content,
    process_export,
    validate_export_outputs,
)
from .registry import (
    get_export_registry,
    get_format_categories,
    is_supported_format,
)
from .utils import get_module_info

FEATURES: dict[str, Any] = {
    "json_export": True,
    "xml_export": True,
    "graphml_export": True,
    "gexf_export": True,
    "pickle_export": True,
    "mcp_integration": True,
}

# --- Public API expected by tests ---


def get_supported_formats() -> list:
    """Return a flat list of supported format names.

    Derived from the canonical :mod:`export.registry` table so the package
    surface and the dispatch tables cannot drift. Order is the registry's
    declaration order (json, xml, graphml, gexf, pickle, txt, dsl).
    """
    return list(get_export_registry().keys())


def get_supported_formats_dict() -> dict:
    """Return supported formats grouped by category (data, graph, text).

    Returns a dict with keys: data_formats, graph_formats, text_formats.
    Use this when you need the categorical grouping rather than a flat list.
    """
    grouped = get_format_categories()
    return {
        "data_formats": grouped["data"],
        "graph_formats": grouped["graph"],
        "text_formats": grouped["text"],
    }


def validate_export_format(format_name: str) -> bool:
    """Return True if the format is supported, False otherwise."""
    return is_supported_format(format_name)


class Exporter:
    """Simple exporter facade used in tests.

    Provides minimal methods that delegate to the internal processor functions.
    """

    def export_gnn_model(self, gnn_content: str, format_name: str) -> dict:
        """Export a GNN content string to a single format inside a temp dir.

        The test suite only checks that a result is returned, not the file IO,
        so we reuse the dict conversion and format validators.
        """
        import tempfile
        from pathlib import Path

        model_data = _gnn_model_to_dict(gnn_content)
        with tempfile.TemporaryDirectory() as tmp:
            out = export_model(model_data, Path(tmp), formats=[format_name])
            return out

    def validate_format(self, format_name: str) -> bool:
        """Validate format."""
        return validate_export_format(format_name)


class MultiFormatExporter:
    """Exporter that produces multiple formats in one call (test helper)."""

    def export_to_multiple_formats(self, gnn_content: str, formats: list[str]) -> dict:
        """Export to multiple formats."""
        import tempfile
        from pathlib import Path

        model_data = _gnn_model_to_dict(gnn_content)
        with tempfile.TemporaryDirectory() as tmp:
            out = export_model(model_data, Path(tmp), formats=formats)
            return out

    def get_supported_formats(self) -> list[str]:
        """Return supported formats."""
        return get_supported_formats()


__all__: list[Any] = [
    "generate_exports",
    "export_single_gnn_file",
    "parse_gnn_content",
    "export_model",
    "export_gnn_model",
    "Exporter",
    "MultiFormatExporter",
    "validate_export_format",
    "export_to_json",
    "export_to_xml",
    "export_to_graphml",
    "export_to_gexf",
    "export_to_pickle",
    "export_to_json_gnn",
    "export_to_json_adjacency_list",
    "export_to_xml_gnn",
    "export_to_python_pickle",
    "export_to_plaintext_summary",
    "export_to_plaintext_dsl",
    "get_module_info",
    "get_supported_formats",
    "get_supported_formats_dict",
    "__version__",
    "FEATURES",
    "HAS_NETWORKX",
    "process_export",
    "validate_export_outputs",
    "get_export_registry",
    "get_format_categories",
]
