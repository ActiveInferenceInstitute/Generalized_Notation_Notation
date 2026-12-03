"""
GNN Markdown section reader and the ``(ok, message)`` export entry points.

``_gnn_model_to_dict`` reads a GNN Markdown file into a section dictionary
(``raw_sections``, ``statespaceblock``, ``connections`` with ``sources`` /
``targets``, ``initialparameterization``). The ``export_to_*`` functions here
keep this module's call convention, returning ``(ok, message)``, and write
through the single export writer family in :mod:`export.formatters`, which
reads this dictionary shape. GEXF and GraphML use NetworkX when available to
retain the source graph and its attributes. The JSON adjacency list requires it.
"""

import logging
import re
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from . import formatters
from .formatters import HAS_NETWORKX

logger = logging.getLogger(__name__)

# --- GNN Parser and Helpers (from original format_exporters.py) ---


def _ensure_path(path_str: str) -> Path:
    """Handle ensure path for internal callers."""
    return Path(path_str)


def _strip_comments_from_multiline_str(m_str: str) -> str:
    """Handle strip comments from multiline str for internal callers."""
    lines = [line.split("#", 1)[0].rstrip() for line in m_str.splitlines()]
    return "\n".join(lines).strip()


def _parse_matrix_string(matrix_str: str) -> Any:
    """Safely parses a string representation of a matrix after stripping comments."""
    from gnn.utils.runtime_safety.safe_eval import (
        MATRIX_MAX_LEN,
        safe_literal_eval,
    )

    processed_str = _strip_comments_from_multiline_str(matrix_str)
    # After stripping comments, processed_str might be empty or just whitespace
    if not processed_str:
        logger.debug(
            f"Matrix string was empty after comment stripping (original: '{matrix_str}')"
        )
        return matrix_str  # Or perhaps None, or an empty list, depending on desired behavior

    # Heuristic to convert GNN's array-like curly braces into valid Python list syntax for ast.literal_eval.
    # This should happen AFTER comment stripping.

    # New, more robust heuristic: If the string contains curly braces but no colons,
    # assume it's a nested array structure (like a multi-dimensional matrix) and convert all braces.
    # This is safer than simple replacement as it avoids accidentally converting dictionaries.
    if "{" in processed_str and ":" not in processed_str:
        processed_str = processed_str.replace("{", "[").replace("}", "]")
    # Recovery to original heuristic for single-level, non-nested structures that might be dicts.
    elif processed_str.startswith("{") and processed_str.endswith("}"):
        inner_content = processed_str[1:-1].strip()
        # If it looks like a dict (contains a colon not inside a tuple/list), leave it.
        # This is a simple check; complex dicts with nested structures might not be covered.
        looks_like_dict = ":" in inner_content and not (
            inner_content.startswith("(") and inner_content.endswith(")")
        )
        if not looks_like_dict:
            # Otherwise, assume GNN's { } means a list-like structure (set or list of items/tuples)
            # Convert to [ ] for ast.literal_eval to parse as a list.
            processed_str = "[" + inner_content + "]"

    try:
        parsed_value = safe_literal_eval(processed_str, max_len=MATRIX_MAX_LEN)

        def convert_structure(item: Any) -> Any:
            """Convert structure."""
            if isinstance(item, set):
                try:
                    return sorted(item)
                except TypeError:
                    return list(item)
            elif isinstance(item, list):
                return [convert_structure(x) for x in item]
            elif isinstance(item, tuple):
                return tuple(convert_structure(x) for x in item)
            elif isinstance(item, dict):
                return {k: convert_structure(v) for k, v in item.items()}
            return item

        parsed_value = convert_structure(parsed_value)

        # and only contains one element that is a list/tuple, unwrap it.
        if (
            isinstance(parsed_value, list)
            and len(parsed_value) == 1
            and isinstance(parsed_value[0], (list, tuple))
            and processed_str.startswith("[(")
            and processed_str.endswith(")]")
        ):
            if (
                processed_str.count("(") == 1 and processed_str.count(")") == 1
            ):  # Check if it was a single tuple in original like {(...)}
                parsed_value = list(parsed_value[0])  # Convert the inner tuple to list

        logger.debug(
            f"Parsed matrix string (original: '{matrix_str}') to (processed for eval: '{processed_str}'): {parsed_value}"
        )
        return parsed_value
    except Exception as e:
        logger.warning(
            f"Could not parse matrix string with ast.literal_eval: '{processed_str}'. Error: {e}. Returning as raw string."
        )
        return matrix_str


def _parse_free_text_section(section_content: str) -> str:
    """Parse free text section."""
    return section_content.strip()


def _parse_state_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse state line."""
    match = re.match(
        r"^\s*([a-zA-Z0-9_']+)\s*(?:\[(.*?)\])?\s*(.*)$", line.split("#")[0].strip()
    )
    if not match:
        return None
    state_id_default, dimensions, attributes_str = match.groups()
    attributes: dict[Any, Any] = {}
    if dimensions:
        attributes["dimensions"] = dimensions
    for kv_match in re.finditer(r'([a-zA-Z0-9_]+)\s*=\s*"([^"]*)"', attributes_str):
        attributes[kv_match.group(1)] = kv_match.group(2)
    state_id = attributes.pop("id_override", state_id_default)
    attributes["original_id"] = state_id_default
    return {"id": state_id, **attributes}


def _parse_transition_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse transition line."""
    from gnn.utils.runtime_safety.safe_eval import (
        MATRIX_MAX_LEN,
        safe_literal_eval,
    )

    pattern = r"^\s*(.*?)\s*([-><]+|-)\s*(.*?)\s*(?::\s*(.*))?$"
    match = re.match(pattern, line.split("#")[0].strip())
    if not match:
        return None
    source_str, operator, target_str, attrs_str = match.groups()

    def clean_variable_list_str(s: str) -> List[str]:
        """Provide clean variable list str behavior."""
        s = s.strip()
        if s.startswith("(") and s.endswith(")"):
            s = s[1:-1]
        return [v.strip() for v in s.split(",") if v.strip()]

    sources, targets = (
        clean_variable_list_str(source_str),
        clean_variable_list_str(target_str),
    )
    attributes: dict[Any, Any] = {}
    if attrs_str:
        for key_attr, value_attr in re.findall(
            r'(\w+)\s*=\s*(".*?"|\'.*?\'|\S+)', attrs_str
        ):
            try:
                attributes[key_attr] = safe_literal_eval(
                    value_attr, max_len=MATRIX_MAX_LEN
                )
            except Exception:
                attributes[key_attr] = value_attr
    return {
        "sources": sources,
        "operator": operator,
        "targets": targets,
        "attributes": attributes,
    }


def _parse_list_items_section(content: str, parser: Callable) -> List[Any]:
    """Parse list items section."""
    items: list[Any] = []
    for line in content.strip().split("\n"):
        if not line or line.startswith("#"):
            continue
        parsed = parser(line)
        if parsed:
            items.append(parsed)
    return items


def _parse_initial_parameterization_section(section_content: str) -> Dict[str, Any]:
    """Parse initial parameterization section."""
    data: dict[Any, Any] = {}
    current_key: Optional[str] = None
    current_value_lines: List[str] = []
    for line in section_content.split("\n"):
        match = re.match(r"^([a-zA-Z0-9_]+)\s*=\s*(.*)", line.strip())
        if match:
            if current_key:
                data[current_key] = _parse_matrix_string("\n".join(current_value_lines))
            current_key = match.group(1)
            current_value_lines = [match.group(2)]
        elif current_key:
            current_value_lines.append(line)
    if current_key:
        data[current_key] = _parse_matrix_string("\n".join(current_value_lines))
    return data


SECTION_PARSERS: dict[str, Any] = {
    "StateSpaceBlock": lambda c: _parse_list_items_section(c, _parse_state_line),
    "Connections": lambda c: _parse_list_items_section(c, _parse_transition_line),
    "InitialParameterization": _parse_initial_parameterization_section,
    # Add other simple parsers here if needed
}


def _gnn_model_to_dict(gnn_file_path_str: str) -> Dict[str, Any]:
    """Handle gnn model to dict for internal callers."""
    gnn_file_path = Path(gnn_file_path_str)
    if not gnn_file_path.is_file():
        raise FileNotFoundError(f"GNN file not found: {gnn_file_path_str}")
    content = gnn_file_path.read_text(encoding="utf-8")
    model: dict[str, Any] = {
        "file_path": str(gnn_file_path),
        "name": gnn_file_path.stem,
        "raw_sections": {},
    }
    section_regex = (
        r"^##\s*([A-Za-z0-9_\s]+?)\s*$(.*?)(?=^##\s*[A-Za-z0-9_\s]+?\s*$|\Z)"
    )
    for match in re.finditer(section_regex, content, re.MULTILINE | re.DOTALL):
        name, raw_content = match.group(1).strip(), match.group(2).strip()
        model["raw_sections"][name] = raw_content
        parser = SECTION_PARSERS.get(name)
        if parser:
            model[name.lower()] = parser(raw_content)
        elif name == "ModelName":
            model["name"] = raw_content
    return model


# --- Export entry points (``(ok, message)`` convention) ---

#: A writer of the single export family: ``(model data, path) -> bool``.
_Writer = Callable[[Dict[str, Any], Path], bool]


def _report(
    writer: _Writer, label: str, gnn_model: Dict[str, Any], path: Union[str, Path]
) -> Tuple[bool, str]:
    """Run a canonical writer and phrase its result as ``(ok, message)``."""
    logger.info("Exporting GNN model to %s: %s", label, path)
    if writer(gnn_model, Path(path)):
        return True, f"Successfully exported GNN model to {label}: {path}"
    return False, f"Failed to export to {label}: {path} (see the log for the cause)"


def export_to_json_gnn(
    gnn_model: Dict[str, Any], output_file_path: Union[str, Path]
) -> Tuple[bool, str]:
    """Write the GNN model dictionary as JSON."""
    return _report(formatters.export_to_json_gnn, "JSON", gnn_model, output_file_path)


def export_to_xml_gnn(
    gnn_model: Dict[str, Any], output_file_path: Union[str, Path]
) -> Tuple[bool, str]:
    """Write the full model dictionary beneath the sanitized model name."""
    writer = partial(formatters.export_to_xml_gnn, recursive_model=True)
    return _report(writer, "XML", gnn_model, output_file_path)


def export_to_python_pickle(
    gnn_model: Dict[str, Any], output_file_path: Union[str, Path]
) -> Tuple[bool, str]:
    """Write the GNN model dictionary as a Python pickle (``.pickle``)."""
    return _report(
        formatters.export_to_python_pickle, "Pickle", gnn_model, output_file_path
    )


def export_to_gexf(
    gnn_model: Dict[str, Any], output_file_path: Union[str, Path]
) -> Tuple[bool, str]:
    """Write the GNN model graph as GEXF."""
    writer = partial(formatters.export_to_gexf, preserve_source_graph=True)
    return _report(writer, "GEXF", gnn_model, output_file_path)


def export_to_graphml(
    gnn_model: Dict[str, Any], output_file_path: Union[str, Path]
) -> Tuple[bool, str]:
    """Write the GNN model graph as GraphML."""
    writer = partial(formatters.export_to_graphml, preserve_source_graph=True)
    return _report(writer, "GraphML", gnn_model, output_file_path)


def export_to_json_adjacency_list(
    gnn_model: Dict[str, Any], output_file_path: Union[str, Path]
) -> Tuple[bool, str]:
    """Write the GNN model graph as a NetworkX JSON adjacency list."""
    if not HAS_NETWORKX:
        return False, "NetworkX not available, JSON adjacency export failed."
    return _report(
        formatters.export_to_json_adjacency_list,
        "JSON Adjacency List",
        gnn_model,
        output_file_path,
    )


def export_to_plaintext_summary(
    gnn_model: Dict[str, Any], output_file_path: Union[str, Path]
) -> Tuple[bool, str]:
    """Write a human-readable plain text summary of the GNN model."""
    return _report(
        formatters.export_to_plaintext_summary,
        "Plaintext Summary",
        gnn_model,
        output_file_path,
    )


def export_to_plaintext_dsl(
    gnn_model: Dict[str, Any], output_file_path: Union[str, Path]
) -> Tuple[bool, str]:
    """Write the GNN model back as GNN Markdown from its raw sections."""
    return _report(
        formatters.export_to_plaintext_dsl, "Plaintext DSL", gnn_model, output_file_path
    )
