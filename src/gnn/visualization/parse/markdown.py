"""Markdown GNN parsing fallback when step-3 parsed JSON is unavailable."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

from gnn.parsers.common import canonical_section_heading, split_variable_bracket_fields
from gnn.parsers.line_grammar import (
    parameter_assignments,
    parse_variable_head,
    unescape_annotation_headings,
)
from gnn.schemas.matrix_literal import (
    MatrixLiteralError,
    bare_parameter_label,
    numeric_declared_shape,
    parse_matrix_literal,
)

from ..matrix.compat import parse_matrix_data

logger = logging.getLogger(__name__)


def _parse_parameter_value(value_str: str, shape: tuple[int, ...] | None = None) -> Any:
    """Read numeric literals with the shared grammar, retaining safe scalar values."""
    from gnn.utils.runtime_safety.safe_eval import safe_literal_eval

    if value_str != "{}":
        try:
            return parse_matrix_literal(value_str, shape)
        except MatrixLiteralError:
            pass
    try:
        # Braced rows are an ordered sequence even for nonnumeric labels.
        # A Python set would collapse equal rows and lose their order.
        if (
            value_str.startswith("{")
            and value_str.endswith("}")
            and value_str != "{}"
            and ":" not in value_str
        ):
            rows = safe_literal_eval("[" + value_str[1:-1] + "]")
            return [list(row) if isinstance(row, tuple) else row for row in rows]
        value = safe_literal_eval(value_str)
        return None if isinstance(value, set) else value
    except (SyntaxError, ValueError, TypeError):
        try:
            # Bound the JSON alternative with the same length and depth guards.
            safe_literal_eval(
                value_str.replace("true", "True")
                .replace("false", "False")
                .replace("null", "None")
            )
            return json.loads(value_str)
        except (SyntaxError, ValueError, TypeError):
            return bare_parameter_label(value_str)


def _numeric_entries(value: Any) -> bool:
    if isinstance(value, list):
        return all(_numeric_entries(item) for item in value)
    return type(value) in (int, float)


def _save_parameters(parsed: Dict[str, Any]) -> None:
    """Read complete assignments against numeric declarations, preserving axis order."""
    shapes = {}
    for line in parsed["sections"].get("StateSpaceBlock", []):
        head = parse_variable_head(line)
        if head is not None:
            name, fields = head
            dimensions, _ = split_variable_bracket_fields(fields)
            shapes[name] = numeric_declared_shape(dimensions)
    lines = parsed["sections"].get("InitialParameterization", [])
    for name, raw in parameter_assignments(lines):
        value = _parse_parameter_value(raw, shapes.get(name))
        if value is not None:
            parsed["parameters"].append({"name": name, "value": value, "raw": raw})
        if isinstance(value, list) and _numeric_entries(value):
            # The separate advisory sample is flat, but must never include
            # digits from a variable name, a row comment or a string entry.
            sample = parse_matrix_data(str(value))
            if sample is not None:
                parsed["matrices"].append(
                    {"data": sample, "definition": f"{name}={raw}"}
                )


def parse_gnn_content(content: str) -> Dict[str, Any]:
    """
    Parse GNN markdown into structured data for visualization.

    Prefer load_visualization_model (JSON-first) when step-3 output exists.
    """
    try:
        parsed: Dict[str, Any] = {
            "sections": {},
            "raw_sections": {},
            "variables": [],
            "connections": [],
            "matrices": [],
            "parameters": [],
            "metadata": {},
        }

        lines = content.split("\n")
        current_section = None
        for line in lines:
            stripped_line = line.strip()
            if not stripped_line:
                continue

            if stripped_line.startswith("##") and not stripped_line.startswith("###"):
                current_section = canonical_section_heading(
                    stripped_line.lstrip("#").strip()
                )
                parsed["sections"].setdefault(current_section, [])
                parsed["raw_sections"].setdefault(current_section, "")
            elif current_section:
                parsed["sections"][current_section].append(stripped_line)
                if parsed["raw_sections"][current_section]:
                    parsed["raw_sections"][current_section] += "\n" + line
                else:
                    parsed["raw_sections"][current_section] = line

                if current_section == "ModelAnnotation":
                    parsed["sections"][current_section][-1] = (
                        unescape_annotation_headings(stripped_line)
                    )
                    continue
                if current_section == "InitialParameterization":
                    continue

                if ":" in stripped_line and "=" not in stripped_line:
                    var_parts = stripped_line.split(":", 1)
                    if len(var_parts) == 2:
                        var_name = var_parts[0].strip()
                        var_type = var_parts[1].strip()
                        parsed["variables"].append({"name": var_name, "type": var_type})
                elif "[" in stripped_line and "type=" in stripped_line:
                    bracket_pos = stripped_line.find("[")
                    if bracket_pos != -1:
                        var_name = stripped_line[:bracket_pos].strip()
                        type_start = stripped_line.find("type=", bracket_pos)
                        if type_start != -1:
                            type_end = (
                                stripped_line.find(",", type_start)
                                if "," in stripped_line[type_start:]
                                else stripped_line.find("]", type_start)
                            )
                            if type_end == -1:
                                type_end = len(stripped_line)
                            var_type = stripped_line[type_start:type_end].strip()
                            parsed["variables"].append(
                                {"name": var_name, "type": var_type}
                            )
                elif (
                    "->" in stripped_line
                    or "\u2192" in stripped_line
                    or ">" in stripped_line
                    or ("-" in stripped_line and current_section == "Connections")
                ):
                    if "->" in stripped_line:
                        conn_parts = stripped_line.split("->", 1)
                    elif "\u2192" in stripped_line:
                        conn_parts = stripped_line.split("\u2192", 1)
                    elif ">" in stripped_line:
                        conn_parts = stripped_line.split(">", 1)
                    else:
                        conn_parts = stripped_line.split("-", 1)

                    if len(conn_parts) == 2:
                        source = conn_parts[0].strip()
                        target = conn_parts[1].strip()
                        if (
                            source
                            and target
                            and (
                                source.replace("_", "").replace("-", "").isalnum()
                                or source in ["s", "o", "\u03c0", "u"]
                            )
                            and (
                                target.replace("_", "").replace("-", "").isalnum()
                                or target in ["s", "o", "\u03c0", "u"]
                            )
                        ):
                            parsed["connections"].append(
                                {"source": source, "target": target}
                            )
                elif ("{" in stripped_line and "}" in stripped_line) or (
                    "[" in stripped_line and "]" in stripped_line
                ):
                    try:
                        matrix_data = parse_matrix_data(stripped_line)
                        if matrix_data is not None:
                            parsed["matrices"].append(
                                {"data": matrix_data, "definition": stripped_line}
                            )
                    except (ValueError, TypeError, SyntaxError):
                        logger.debug(
                            "Best-effort matrix parsing failed for line: %s",
                            stripped_line[:80],
                        )

        _save_parameters(parsed)

        return parsed

    except Exception as e:
        return {
            "error": str(e),
            "sections": {},
            "raw_sections": {},
            "variables": [],
            "connections": [],
            "matrices": [],
            "parameters": [],
            "metadata": {},
        }
