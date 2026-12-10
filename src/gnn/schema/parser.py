#!/usr/bin/env python3
"""
GNN Schema Module  — JSON Schema definitions and validation for parsed GNN objects.

Provides:
  - GNNParseError: structured error with code, line number, and message
  - GNN_MODEL_SCHEMA: JSON Schema dict for a single parsed GNN model
  - validate_gnn_object(): validates a dict against the schema
  - parse_connections(): extracts edges with optional annotations
  - validate_matrix_dimensions(): cross-checks parameterization vs declarations
  - validate_required_sections() / validate_compliance_sections(): the parse
    and compliance levels of gnn.schemas.section_contract
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from gnn.parsers.common import ParseError, split_variable_bracket_fields
from gnn.parsers.line_grammar import (
    parse_connection_line,
    parse_variable_head,
    strip_line_comment,
)
from gnn.schemas.section_contract import (
    PARSE_REQUIRED_SECTIONS,
    SectionLevel,
    missing_required_sections,
)

from .parameter_dimensions import (
    validate_matrix_dimensions as validate_matrix_dimensions,
)
from .types import GNNConnectionEdge, GNNObjectValidation, GNNParseError, GNNVariable

logger = logging.getLogger(__name__)

# ─── Connection Parsing ─────────────────────────────────────────────────────────

# Connection, variable and comment rules live in gnn.parsers.line_grammar,
# shared with MarkdownGNNParser (core-041).


def parse_connections(
    content: str,
    *,
    known_variables: Optional[set] = None,
    file_path: Optional[str] = None,
) -> Tuple[List[GNNConnectionEdge], List[GNNParseError]]:
    """
    Parse the Connections section of a GNN file.

    Args:
        content: Full GNN file content (or just the Connections section).
        known_variables: Set of declared variable names for cross-validation.
        file_path: Optional source file for error reporting.

    Returns:
        (connections, errors) tuple.
    """
    connections: List[GNNConnectionEdge] = []
    errors: List[GNNParseError] = []

    # Find the ## Connections section
    in_connections = False
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()

        # Detect section boundaries
        if line.startswith("## "):
            section_name = line[3:].strip()
            in_connections = section_name == "Connections"
            continue

        if not in_connections:
            continue
        if not line or line.startswith("#"):
            continue

        line = strip_line_comment(line)
        if not line:
            continue

        parsed = parse_connection_line(line)
        if parsed:
            sources = list(parsed.sources)
            targets = list(parsed.targets)
            for source, target in parsed.edges():
                connections.append(
                    GNNConnectionEdge(
                        source=source,
                        target=target,
                        directed=parsed.directed,
                        label=parsed.label,
                        line=line_no,
                    )
                )

            # Cross-validate against declared variables
            if known_variables is not None:
                for name in dict.fromkeys([*sources, *targets]):
                    if name not in known_variables:
                        errors.append(
                            GNNParseError(
                                code="GNN-W002",
                                message=f"Connection references undeclared variable '{name}'",
                                line=line_no,
                                file=file_path,
                                severity="warning",
                            )
                        )
        else:
            errors.append(
                GNNParseError(
                    code="GNN-E005",
                    message=f"Unparseable connection: '{line}'",
                    line=line_no,
                    file=file_path,
                )
            )

    return connections, errors


# ─── Variable Parsing (enhanced) ────────────────────────────────────────────────


def parse_state_space(
    content: str,
    *,
    file_path: Optional[str] = None,
) -> Tuple[List[GNNVariable], List[GNNParseError]]:
    """
    Parse the StateSpaceBlock section of a GNN file.

    Returns:
        (variables, errors) tuple.
    """
    variables: List[GNNVariable] = []
    errors: List[GNNParseError] = []
    seen_names: set = set()

    in_ssb = False
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()

        if line.startswith("## "):
            section_name = line[3:].strip()
            in_ssb = section_name == "StateSpaceBlock"
            continue

        if not in_ssb:
            continue
        if not line or line.startswith("#"):
            continue

        line = strip_line_comment(line)
        if not line:
            continue
        head = parse_variable_head(line)
        if head is None:
            errors.append(
                GNNParseError(
                    code="GNN-E005",
                    message=f"Unparseable variable declaration: '{line}' "
                    "(expected name[dims,type=...])",
                    line=line_no,
                    file=file_path,
                )
            )
            continue

        name, bracket_body = head
        try:
            dims, attributes = split_variable_bracket_fields(bracket_body)
        except ParseError as error:
            errors.append(
                GNNParseError(
                    code="GNN-E005",
                    message=f"Invalid declaration for '{name}': {error}",
                    line=line_no,
                    file=file_path,
                )
            )
            continue

        if name in seen_names:
            errors.append(
                GNNParseError(
                    code="GNN-E004",
                    message=f"Duplicate variable declaration: '{name}'",
                    line=line_no,
                    file=file_path,
                )
            )
        seen_names.add(name)

        variables.append(
            GNNVariable(
                name=name,
                dimensions=dims,
                dtype=attributes.get("type", "float"),
                default=attributes.get("default"),
                line=line_no,
            )
        )

    return variables, errors


# ─── Matrix Dimension Validation ─────────────────────────────────────────────────


# ─── JSON Schema ─────────────────────────────────────────────────────────────────

GNN_MODEL_SCHEMA: Dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://activeinference.org/gnn/model.schema.json",
    "title": "GNN Model",
    "description": "Schema for a parsed GNN (Generalized Notation Notation) model object.",
    "type": "object",
    "required": [
        "gnn_section",
        "gnn_version",
        "model_name",
        "state_space",
        "connections",
    ],
    "properties": {
        "gnn_section": {
            "type": "string",
            "description": "Short model identifier (no spaces).",
            "pattern": r"^[A-Za-z][A-Za-z0-9_]*$",
        },
        "gnn_version": {
            "type": "string",
            "description": "GNN language version.",
            "enum": ["1", "1.0", "1.1"],
        },
        "model_name": {
            "type": "string",
            "description": "Human-readable model name.",
            "minLength": 1,
        },
        "model_annotation": {
            "type": "string",
            "description": "Optional free-text model description.",
        },
        "state_space": {
            "type": "array",
            "description": "List of variable declarations.",
            "items": {
                "type": "object",
                "required": ["name", "dimensions", "dtype"],
                "properties": {
                    "name": {"type": "string"},
                    "dimensions": {
                        "type": "array",
                        "items": {"type": ["string", "integer"]},
                    },
                    "dtype": {"type": "string", "enum": ["float", "int", "bool"]},
                    "default": {"type": ["string", "null"]},
                },
            },
        },
        "connections": {
            "type": "array",
            "description": "List of edges between state-space variables.",
            "items": {
                "type": "object",
                "required": ["source", "target", "directed"],
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "directed": {"type": "boolean"},
                    "label": {"type": ["string", "null"]},
                },
            },
        },
        "initial_parameterization": {
            "type": "object",
            "description": "Variable name → matrix values (as nested lists).",
            "additionalProperties": True,
        },
    },
}


def check_gnn_object(obj: Dict[str, Any]) -> GNNObjectValidation:
    """Validate a model object and report whether JSON Schema was available."""
    try:
        import jsonschema
    except ImportError:
        missing = [key for key in GNN_MODEL_SCHEMA["required"] if key not in obj]
        return GNNObjectValidation(
            "required-keys", [f"Missing required key: '{key}'" for key in missing]
        )

    validator = jsonschema.Draft202012Validator(GNN_MODEL_SCHEMA)
    return GNNObjectValidation(
        "draft-2020-12",
        [error.message for error in sorted(validator.iter_errors(obj), key=str)],
    )


def validate_gnn_object(obj: Dict[str, Any]) -> List[str]:
    """Return validation errors. Use check_gnn_object to inspect validation depth."""
    report = check_gnn_object(obj)
    if report.mode == "required-keys":
        logger.warning("jsonschema unavailable; checked required GNN model keys only")
    return report.errors


# ─── Required Sections Validation ────────────────────────────────────────────────

#: Parse-level required sections (``GNN-E001``), from the section contract.
REQUIRED_SECTIONS: set[Any] = set(PARSE_REQUIRED_SECTIONS)


def validate_required_sections(
    content: str,
    *,
    file_path: Optional[str] = None,
) -> List[GNNParseError]:
    """Report each missing parse-level section as a ``GNN-E001`` error.

    The parse level is ``gnn.schemas.section_contract.PARSE_REQUIRED_SECTIONS``;
    errors follow the contract's order, never set order.
    """
    return [
        GNNParseError(
            code="GNN-E001",
            message=f"Missing required section: '## {section}'",
            file=file_path,
        )
        for section in missing_required_sections(content, SectionLevel.PARSE)
    ]


def validate_compliance_sections(
    content: str,
    *,
    file_path: Optional[str] = None,
) -> List[GNNParseError]:
    """Report each missing compliance-only section as a ``GNN-W004`` warning.

    Covers the sections ``COMPLIANCE_REQUIRED_SECTIONS`` requires beyond the
    parse level; a missing parse-level section is already ``GNN-E001``.
    """
    return [
        GNNParseError(
            code="GNN-W004",
            message=(f"Missing section required for compliance: '## {section}'"),
            file=file_path,
            severity="warning",
        )
        for section in missing_required_sections(content, SectionLevel.COMPLIANCE)
        if section not in PARSE_REQUIRED_SECTIONS
    ]
