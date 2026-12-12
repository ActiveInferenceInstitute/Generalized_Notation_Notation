"""
Common Infrastructure for GNN Parsers

This module provides the shared infrastructure used by all GNN parsers,
including the internal representation, AST nodes, and base classes.

Author: @docxology
Date: 2025-01-11
License: MIT
"""

import logging
import re
import uuid
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Dict,
    List,
    Optional,
    Protocol,
    Set,
    Type,
    TypeVar,
    Union,
    cast,
)

if TYPE_CHECKING:
    from gnn.types import ValidationResult

from gnn.parsers.converters import ConversionError as _CanonicalConversionError
from gnn.parsers.identifiers import restore_identifiers
from gnn.types.syntax import (
    ASTNode as ASTNode,
)
from gnn.types.syntax import (
    ASTVisitor as ASTVisitor,
)
from gnn.types.syntax import (
    Connection as Connection,
)
from gnn.types.syntax import (
    ConnectionType as ConnectionType,
)
from gnn.types.syntax import (
    DataType as DataType,
)
from gnn.types.syntax import (
    Equation as Equation,
)
from gnn.types.syntax import (
    GNNFormat as GNNFormat,
)
from gnn.types.syntax import (
    GNNInternalRepresentation as GNNInternalRepresentation,
)
from gnn.types.syntax import (
    OntologyMapping as OntologyMapping,
)
from gnn.types.syntax import (
    Parameter as Parameter,
)
from gnn.types.syntax import (
    ParseResult as ParseResult,
)
from gnn.types.syntax import (
    Section as Section,
)
from gnn.types.syntax import (
    TimeSpecification as TimeSpecification,
)
from gnn.types.syntax import (
    Variable as Variable,
)
from gnn.types.syntax import (
    VariableType as VariableType,
)

logger = logging.getLogger(__name__)

# Type variables for generic types
T = TypeVar("T")
E = TypeVar("E", bound=Enum)
K = TypeVar("K")
V = TypeVar("V")

# ================================
# MARKDOWN SECTION HEADINGS
# ================================

#: Canonical ``## `` section names of the GNN markdown format. A heading that
#: differs from one of these only by whitespace names the same section, so
#: ``## ActInf Ontology Annotation`` and ``## ActInfOntologyAnnotation`` are one
#: section in every reader -- not only in :class:`~gnn.parsers.markdown_parser.MarkdownGNNParser`.
GNN_SECTION_HEADINGS: tuple[str, ...] = (
    "GNNSection",
    "GNNVersionAndFlags",
    "ModelName",
    "ModelAnnotation",
    "StateSpaceBlock",
    "Connections",
    "InitialParameterization",
    "Equations",
    "Time",
    "ActInfOntologyAnnotation",
    "ModelParameters",
    "Footer",
    "Signature",
)


def collapse_heading_whitespace(heading: str) -> str:
    """Collapse whitespace so two heading spellings compare structurally."""
    return re.sub(r"\s+", "", heading)


def match_section_heading(heading: str) -> Optional[str]:
    """Return the canonical section name ``heading`` names, else ``None``.

    Only whitespace differences match. Any other spelling difference returns
    ``None`` so that an unrecognized heading stays visible as itself instead of
    being folded into a section it does not name.
    """
    collapsed = collapse_heading_whitespace(heading)
    for name in GNN_SECTION_HEADINGS:
        if collapse_heading_whitespace(name) == collapsed:
            return name
    return None


def canonical_section_heading(heading: str) -> str:
    """Return the canonical name for a known section heading, else ``heading``.

    Readers use this to key sections by the same names the GNN parser uses,
    whatever whitespace spelling the source document declares.
    """
    return match_section_heading(heading) or heading


# ================================
# EXCEPTIONS AND ERRORS
# ================================


class ParseError(Exception):
    """Base exception for parsing errors."""

    def __init__(
        self,
        message: str,
        line: Optional[int] = None,
        column: Optional[int] = None,
        source: Optional[str] = None,
    ) -> None:
        """Initialize the instance."""
        self.message = message
        self.line = line
        self.column = column
        self.source = source
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        """Format the error message with location information."""
        msg = self.message
        if self.source:
            msg = f"{self.source}: {msg}"
        if self.line is not None:
            msg = f"Line {self.line}: {msg}"
            if self.column is not None:
                msg = f"Line {self.line}, Column {self.column}: {msg}"
        return msg


class ValidationError(Exception):
    """Exception for validation errors."""


class ValidationWarning(Warning):
    """Warning for validation issues."""


class ConversionError(_CanonicalConversionError):
    """Earlier ConversionError, kept for the gnn.parsers.converters migration."""

    def __init__(self, *args: object) -> None:
        warnings.warn(
            "gnn.parsers.common.ConversionError is the earlier name; import from "
            "gnn.parsers.converters instead",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args)


# ================================
# ENUMS AND CONSTANTS
# ================================


FORMAT_EXTENSION_MAP: Dict[str, GNNFormat] = {
    ".md": GNNFormat.MARKDOWN,
    ".markdown": GNNFormat.MARKDOWN,
    ".gnn": GNNFormat.MARKDOWN,
    ".dsl": GNNFormat.MARKDOWN,
    ".scala": GNNFormat.SCALA,
    ".lean": GNNFormat.LEAN,
    ".v": GNNFormat.COQ,
    ".py": GNNFormat.PYTHON,
    ".bnf": GNNFormat.BNF,
    ".ebnf": GNNFormat.EBNF,
    ".thy": GNNFormat.ISABELLE,
    ".mac": GNNFormat.MAXIMA,
    ".max": GNNFormat.MAXIMA,
    ".xml": GNNFormat.XML,
    ".pnml": GNNFormat.PNML,
    ".json": GNNFormat.JSON,
    ".proto": GNNFormat.PROTOBUF,
    ".yaml": GNNFormat.YAML,
    ".yml": GNNFormat.YAML,
    ".xsd": GNNFormat.XSD,
    ".asn1": GNNFormat.ASN1,
    ".pkl": GNNFormat.PKL,
    ".pickle": GNNFormat.PICKLE,
    ".als": GNNFormat.ALLOY,
    ".z": GNNFormat.Z_NOTATION,
    ".zed": GNNFormat.Z_NOTATION,
    ".tla": GNNFormat.TLA_PLUS,
    ".agda": GNNFormat.AGDA,
    ".hs": GNNFormat.HASKELL,
}

FORMAT_OUTPUT_EXTENSION_MAP: Dict[GNNFormat, str] = {
    GNNFormat.MARKDOWN: ".md",
    GNNFormat.SCALA: ".scala",
    GNNFormat.LEAN: ".lean",
    GNNFormat.COQ: ".v",
    GNNFormat.PYTHON: ".py",
    GNNFormat.BNF: ".bnf",
    GNNFormat.EBNF: ".ebnf",
    GNNFormat.ISABELLE: ".thy",
    GNNFormat.MAXIMA: ".max",
    GNNFormat.XML: ".xml",
    GNNFormat.PNML: ".pnml",
    GNNFormat.JSON: ".json",
    GNNFormat.PROTOBUF: ".proto",
    GNNFormat.YAML: ".yaml",
    GNNFormat.XSD: ".xsd",
    GNNFormat.ASN1: ".asn1",
    GNNFormat.PKL: ".pkl",
    GNNFormat.PICKLE: ".pickle",
    GNNFormat.ALLOY: ".als",
    GNNFormat.Z_NOTATION: ".z",
    GNNFormat.TLA_PLUS: ".tla",
    GNNFormat.AGDA: ".agda",
    GNNFormat.HASKELL: ".hs",
}


def is_binary_pickle_payload(file_path: Union[str, Path]) -> bool:
    """Return True when a path clearly contains binary pickle bytes."""
    path = Path(file_path)
    try:
        with path.open("rb", buffering=0) as stream:
            sample = stream.read(16)
    except OSError:
        return False
    return sample.startswith(b"\x80") or b"\x00" in sample


def detect_gnn_format_from_path(file_path: Union[str, Path]) -> GNNFormat:
    """Detect a GNN format from path extension and deterministic pickle routing."""
    path = Path(file_path)
    extension = path.suffix.lower()
    if extension == ".pkl" and is_binary_pickle_payload(path):
        logger.warning(
            "Binary pickle payload detected in .pkl file %s; prefer .pickle for binary pickle inputs.",
            path,
        )
        return GNNFormat.PICKLE
    try:
        return FORMAT_EXTENSION_MAP[extension]
    except KeyError as exc:
        raise ValueError(f"Unknown file extension: {extension}") from exc


def get_supported_gnn_extensions(include_binary_pickle: bool = True) -> List[str]:
    """Return registered input extensions for GNN model discovery."""
    extensions = sorted(FORMAT_EXTENSION_MAP)
    if not include_binary_pickle:
        extensions = [ext for ext in extensions if ext != ".pickle"]
    return extensions


def get_extension_for_format(format_type: GNNFormat) -> str:
    """Return the canonical output extension for a GNN format."""
    return FORMAT_OUTPUT_EXTENSION_MAP.get(format_type, f".{format_type.value}")


class PrintVisitor(ASTVisitor):
    """Visitor that prints the AST structure."""

    def __init__(self, indent: int = 0) -> None:
        """Initialize the instance."""
        self.indent = indent

    def visit(self, node: ASTNode) -> str:
        """Visit and print a node."""
        indent_str = "  " * self.indent
        result = f"{indent_str}{node.node_type}"

        if hasattr(node, "name"):
            result += f": {node.name}"
        elif hasattr(node, "label") and node.label:
            result += f": {node.label}"

        # Visit children with increased indentation
        child_visitor = PrintVisitor(self.indent + 1)
        for child in node.get_children():
            result += "\n" + child.accept(child_visitor)

        return result


# ================================
# PARSER PROTOCOLS AND INTERFACES
# ================================


class GNNParser(Protocol):
    """Protocol defining the interface for GNN parsers."""

    def parse_file(self, file_path: str) -> "ParseResult":
        """Parse a GNN file and return the result."""
        ...

    def parse_string(self, content: str) -> "ParseResult":
        """Parse GNN content from a string."""
        ...

    def get_supported_extensions(self) -> List[str]:
        """Get file extensions supported by this parser."""
        ...


class GNNSerializer(Protocol):
    """Protocol defining the interface for GNN serializers."""

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Serialize a GNN model to string format."""
        ...

    def serialize_to_file(
        self, model: GNNInternalRepresentation, file_path: str
    ) -> None:
        """Serialize a GNN model to a file."""
        ...


# ================================
# BASE PARSER IMPLEMENTATION
# ================================


class BaseGNNParser(ABC):
    """Abstract base class for GNN parsers."""

    def __init__(self) -> None:
        """Initialize the instance."""
        self.current_file: Optional[str] = None
        self.current_line: int = 0
        self.current_column: int = 0

    EMBEDDED_JSON_PATTERNS: ClassVar[list[str]] = []
    """Regex patterns locating embedded ``MODEL_DATA`` JSON in comments.

    Each concrete parser declares its own comment prefixes (e.g. ``//`` for
    Scala, ``--`` for Lean). Empty by default: parsers without embedded data
    inherit a no-op extractor.
    """

    EMBEDDED_LENIENT_MODEL_NAME: ClassVar[str] = "Unknown Model"
    """Default model name applied by the lenient embedded-data applier."""

    @abstractmethod
    def parse_file(self, file_path: str) -> ParseResult:
        """Parse a GNN file."""

    @abstractmethod
    def parse_string(self, content: str) -> ParseResult:
        """Parse GNN content from string."""

    @abstractmethod
    def get_supported_extensions(self) -> List[str]:
        """Get supported file extensions."""

    def create_parse_error(
        self, message: str, line: Optional[int] = None, column: Optional[int] = None
    ) -> ParseError:
        """Create a parse error with location information."""
        return ParseError(
            message=message,
            line=line or self.current_line,
            column=column or self.current_column,
            source=self.current_file,
        )

    def create_empty_model(
        self, name: str = "Unnamed Model"
    ) -> GNNInternalRepresentation:
        """Create an empty GNN model."""
        return GNNInternalRepresentation(
            model_name=name, created_at=datetime.now(), modified_at=datetime.now()
        )

    def _extract_embedded_json_data(self, content: str) -> Optional[Dict[str, Any]]:
        """Extract embedded JSON model data using this parser's comment patterns.

        Concrete parsers declare their ``MODEL_DATA`` comment patterns in the
        :attr:`EMBEDDED_JSON_PATTERNS` class attribute; the first pattern whose
        captured JSON parses wins.
        """
        return extract_embedded_json_data(content, self.EMBEDDED_JSON_PATTERNS)

    @staticmethod
    def _restore_embedded_extensions(
        model: "GNNInternalRepresentation", embedded_data: Dict[str, Any]
    ) -> None:
        """Restore what MODEL_DATA carries beyond the structured fields.

        ``extensions`` holds the sections the structured fields do not
        (``gnn_section``, ``flags``, ``footer``, ``signature`` and custom
        sections); every format reader restores it so those sections survive
        a round trip through any serializer that embeds MODEL_DATA.
        """
        extensions = embedded_data.get("extensions")
        if isinstance(extensions, dict):
            model.extensions.update(extensions)
        checksum = embedded_data.get("checksum")
        if checksum is not None:
            model.checksum = checksum

    @staticmethod
    def _read_embedded_parameters(
        data: Dict[str, Any],
        *,
        default_type: Optional[str] = None,
        default_description: Optional[str] = None,
    ) -> list[Parameter]:
        """Restore authored sections and literal metadata, accepting both type_hint and param_type."""
        return [
            Parameter(
                name=entry["name"],
                value=entry["value"],
                type_hint=entry.get("type_hint", entry.get("param_type", default_type)),
                description=entry.get("description", default_description),
                section=entry.get("section"),
                metadata=entry.get("metadata", {}),
            )
            for entry in data.get("parameters", [])
        ]

    @staticmethod
    def _read_embedded_equations(embedded_data: Dict[str, Any]) -> list[Equation]:
        """Accept older equation text and structured equation records."""
        return [
            Equation(content=entry)
            if isinstance(entry, str)
            else Equation(
                label=entry.get("label"),
                content=entry["content"],
                format=entry.get("format", "latex"),
                description=entry.get("description"),
            )
            for entry in (embedded_data.get("equations") or [])
        ]

    def _parse_from_embedded_data(
        self, embedded_data: Dict[str, Any], result: ParseResult
    ) -> ParseResult:
        """Parse a model from embedded JSON data (shared strict variant).

        Replaces the per-parser copies of this routine (scala, lean, coq,
        isabelle, python, haskell, TLA, agda), which were verbatim identical.
        """
        try:
            # Create model from embedded data
            model = GNNInternalRepresentation(
                model_name=embedded_data.get("model_name", "Unknown Model"),
                annotation=embedded_data.get("annotation", ""),
                version=embedded_data.get("version", "1.0"),
                checksum=embedded_data.get("checksum"),
                extensions=embedded_data.get("extensions", {}),
            )

            # Parse variables
            for var_data in embedded_data.get("variables", []):
                var = Variable(
                    name=var_data["name"],
                    var_type=VariableType(var_data["var_type"]),
                    data_type=DataType(var_data["data_type"]),
                    dimensions=var_data.get("dimensions", []),
                    description=var_data.get("description"),
                    constraints=var_data.get("constraints", {}),
                )
                model.variables.append(var)

            # Parse connections
            for conn_data in embedded_data.get("connections", []):
                conn = Connection(
                    annotation=conn_data.get("annotation"),
                    weight=conn_data.get("weight"),
                    description=conn_data.get("description"),
                    source_variables=conn_data["source_variables"],
                    target_variables=conn_data["target_variables"],
                    connection_type=ConnectionType(conn_data["connection_type"]),
                )
                model.connections.append(conn)

            model.parameters.extend(
                self._read_embedded_parameters(embedded_data, default_type="constant")
            )

            # Set time specification if present
            if embedded_data.get("time_specification"):
                time_data = embedded_data["time_specification"]
                model.time_specification = TimeSpecification(
                    time_type=time_data.get("time_type", "dynamic"),
                    discretization=time_data.get("discretization"),
                    horizon=time_data.get("horizon"),
                    step_size=time_data.get("step_size"),
                    metadata=time_data.get("metadata", {}),
                )

            # Set ontology mappings if present
            if embedded_data.get("ontology_mappings"):
                for mapping_data in embedded_data["ontology_mappings"]:
                    mapping = OntologyMapping(
                        variable_name=mapping_data["variable_name"],
                        ontology_term=mapping_data["ontology_term"],
                        description=mapping_data.get("description"),
                    )
                    model.ontology_mappings.append(mapping)

            model.equations.extend(self._read_embedded_equations(embedded_data))
            restore_identifiers(model, embedded_data)
            result.model = model
            result.success = True
            return result

        except Exception as e:
            result.add_error(f"Failed to parse embedded data: {e}")
            return result

    def _parse_embedded_data_lenient(
        self, embedded_data: Dict[str, Any], result: ParseResult
    ) -> ParseResult:
        """Apply embedded JSON data onto ``result.model`` in place.

        Lenient counterpart of :meth:`_parse_from_embedded_data`: enum fields
        use ``.get`` defaults instead of strict casts and the existing model
        object is mutated rather than replaced. Used by parsers whose
        round-trip fidelity relies on re-reading embedded ``MODEL_DATA``.
        """
        try:
            result.model.model_name = embedded_data.get(
                "model_name", self.EMBEDDED_LENIENT_MODEL_NAME
            )
            result.model.annotation = embedded_data.get("annotation", "")
            result.model.version = embedded_data.get("version", result.model.version)
            result.model.checksum = embedded_data.get("checksum", result.model.checksum)
            result.model.extensions.update(embedded_data.get("extensions", {}))

            # Restore variables
            for var_data in embedded_data.get("variables", []):
                var = Variable(
                    name=var_data["name"],
                    var_type=VariableType(var_data.get("var_type", "hidden_state")),
                    data_type=DataType(var_data.get("data_type", "categorical")),
                    dimensions=var_data.get("dimensions", []),
                    description=var_data.get("description"),
                    constraints=var_data.get("constraints", {}),
                )
                result.model.variables.append(var)

            # Restore connections
            for conn_data in embedded_data.get("connections", []):
                conn = Connection(
                    annotation=conn_data.get("annotation"),
                    weight=conn_data.get("weight"),
                    description=conn_data.get("description"),
                    source_variables=conn_data.get("source_variables", []),
                    target_variables=conn_data.get("target_variables", []),
                    connection_type=ConnectionType(
                        conn_data.get("connection_type", "directed")
                    ),
                )
                result.model.connections.append(conn)

            result.model.parameters.extend(
                self._read_embedded_parameters(embedded_data)
            )

            # Restore time specification
            if embedded_data.get("time_specification"):
                time_data = embedded_data["time_specification"]
                result.model.time_specification = TimeSpecification(
                    time_type=time_data.get("time_type", "dynamic"),
                    discretization=time_data.get("discretization"),
                    horizon=time_data.get("horizon"),
                    step_size=time_data.get("step_size"),
                    metadata=time_data.get("metadata", {}),
                )

            # Restore ontology mappings
            for mapping_data in embedded_data.get("ontology_mappings", []):
                mapping = OntologyMapping(
                    variable_name=mapping_data.get("variable_name", ""),
                    ontology_term=mapping_data.get("ontology_term", ""),
                    description=mapping_data.get("description"),
                )
                result.model.ontology_mappings.append(mapping)

            result.model.equations.extend(self._read_embedded_equations(embedded_data))
            restore_identifiers(result.model, embedded_data)
            return result

        except Exception as e:
            result.add_error(f"Failed to parse embedded data: {e}")
            return result


def normalize_variable_name(name: str) -> str:
    """
    Normalize variable name for consistent reference.

    This function ensures that variable names are treated consistently
    throughout the codebase, regardless of case or minor variations.

    Args:
        name: Variable name to normalize

    Returns:
        Normalized variable name
    """
    # Remove any whitespace first so 'pi' check works on trimmed input
    name = name.strip()

    # Handle special Unicode characters like π
    if name == "π" or name.lower() == "pi":
        return "π"  # Standardize on Unicode π

    # Keep case sensitivity for specific Active Inference standard variables
    if name in ["A", "B", "C", "D", "E", "F", "G"]:
        return name

    return name


def split_variable_bracket_fields(text: str) -> tuple[list[str], dict[str, str]]:
    """Separate ordered dimensions from attributes and reject conflicting values."""
    dimensions: list[str] = []
    attributes: dict[str, str] = {}
    for item in text.split(","):
        token = item.strip()
        key, separator, value = token.partition("=")
        if separator:
            key, value = key.strip(), value.strip()
            if key in attributes and attributes[key] != value:
                raise ParseError(f"Conflicting values for variable attribute '{key}'")
            attributes[key] = value
        elif token:
            dimensions.append(token)
    return dimensions, attributes


def parse_dimensions(dim_str: str) -> List[int]:
    """Parse dimension string like '[2,3,4]' or '[2,3,type=float]' into list of integers."""
    try:
        # Remove brackets and split by comma
        dim_str = dim_str.strip("[]")
        if not dim_str:
            return []

        dimensions: list[Any] = []
        for dim in dim_str.split(","):
            dim = dim.strip()
            # Stop parsing if we encounter a type specification
            if dim.startswith("type="):
                break
            if dim.isdigit():
                dimensions.append(int(dim))
            else:
                # Handle symbolic dimensions by defaulting to 1
                dimensions.append(1)

        return dimensions
    except (ValueError, TypeError, AttributeError):
        return [1]  # Default dimension


def safe_enum_convert(
    enum_class: Type[E], value: Any, default: Optional[E] = None
) -> Optional[E]:
    """Safely convert string to enum, handling case insensitivity.

    Returns the converted enum value, the provided default, or None if no
    default was given and conversion failed.
    """
    if isinstance(value, enum_class):
        return value

    if isinstance(value, str):
        # Try exact match first
        try:
            return enum_class(value)
        except ValueError as e:
            logger.debug("Exact enum match failed, trying lowercase: %s", e)

        # Try lowercase
        try:
            return enum_class(value.lower())
        except ValueError as e:
            logger.debug("Lowercase enum match failed, trying uppercase: %s", e)

        # Try uppercase
        try:
            return enum_class(value.upper())
        except ValueError as e:
            logger.debug(
                "All enum conversions failed, falling through to default: %s", e
            )

    return default


# Tier 1: exact single-uppercase-letter Active Inference matrix/vector conventions
_ACTINF_SINGLE_CHAR: Dict[str, VariableType] = {
    "A": VariableType.LIKELIHOOD_MATRIX,
    "B": VariableType.TRANSITION_MATRIX,
    "C": VariableType.PREFERENCE_VECTOR,
    "D": VariableType.PRIOR_VECTOR,
    "E": VariableType.POLICY,  # Habit / initial policy prior
    "F": VariableType.HIDDEN_STATE,  # Variational free energy → state space
    "G": VariableType.POLICY,  # Expected free energy drives policy
}


def infer_variable_type(name: str) -> VariableType:
    """
    Infer variable type from its name according to Active Inference conventions.

    Three matching tiers in priority order:
      1. Exact single-char (uppercase A-G, Unicode π)
      2. Lowercase first-char prefix (s→state, o→obs, u/a→action)
      3. Substring in full name (descriptive longer names)

    Args:
        name: Variable name

    Returns:
        Inferred variable type
    """
    name_lower = name.lower()

    # Tier 1: exact single-char matches
    if name == "π" or name_lower == "pi":
        return VariableType.POLICY
    if name in _ACTINF_SINGLE_CHAR:
        return _ACTINF_SINGLE_CHAR[name]

    # Tier 2: lowercase first-char prefix conventions
    if name_lower.startswith("s"):
        return VariableType.HIDDEN_STATE
    if name_lower.startswith("o"):
        return VariableType.OBSERVATION
    if name_lower.startswith("u") or name_lower.startswith("a"):
        return VariableType.ACTION

    # Tier 3: substring match for longer descriptive names
    if "state" in name_lower or "hidden" in name_lower:
        return VariableType.HIDDEN_STATE
    if "obs" in name_lower or "perception" in name_lower:
        return VariableType.OBSERVATION
    if "action" in name_lower or "control" in name_lower:
        return VariableType.ACTION
    if "policy" in name_lower or "pi" in name_lower or "habit" in name_lower:
        return VariableType.POLICY
    if "prior" in name_lower:
        return VariableType.PRIOR_VECTOR
    if "likelihood" in name_lower:
        return VariableType.LIKELIHOOD_MATRIX
    if "transition" in name_lower:
        return VariableType.TRANSITION_MATRIX
    if "preference" in name_lower or "utility" in name_lower:
        return VariableType.PREFERENCE_VECTOR

    return VariableType.HIDDEN_STATE


def parse_connection_operator(op: str) -> ConnectionType:
    """Parse connection operator string to ConnectionType."""
    op = op.strip()

    if op in [">", "->"]:
        return ConnectionType.DIRECTED
    elif op == "-":
        return ConnectionType.UNDIRECTED
    elif op == "|":
        return ConnectionType.CONDITIONAL
    elif op == "<->":
        return ConnectionType.BIDIRECTIONAL
    else:
        return ConnectionType.DIRECTED  # Default


def extract_embedded_json_data(
    content: str, patterns: List[str]
) -> Optional[Dict[str, Any]]:
    """Extract embedded JSON model data from source file content.

    Tries each pattern in order, returning the first successfully parsed JSON object.

    Args:
        content: Source file content to search.
        patterns: List of regex patterns with one capture group for the JSON body.

    Returns:
        Parsed dict if found, None otherwise.
    """
    import json
    import re

    for pattern in patterns:
        match = re.search(pattern, content, re.DOTALL | re.MULTILINE)
        if match:
            try:
                return cast("dict[str, Any] | None", json.loads(match.group(1)))
            except json.JSONDecodeError as e:
                logger.debug("Pattern did not yield valid JSON, trying next: %s", e)
                continue
    return None


# Export all public classes and functions
__all__: list[Any] = [
    "ParseError",
    "ValidationError",
    "ValidationWarning",
    "ConversionError",
    "GNNFormat",
    "VariableType",
    "DataType",
    "ConnectionType",
    "ASTNode",
    "Variable",
    "Connection",
    "Parameter",
    "Equation",
    "TimeSpecification",
    "OntologyMapping",
    "Section",
    "GNNInternalRepresentation",
    "ParseResult",
    "ASTVisitor",
    "PrintVisitor",
    "BaseGNNParser",  # GNNParser and GNNSerializer Protocols are internal; use BaseGNNParser ABC
    "normalize_variable_name",
    "parse_dimensions",
    "infer_variable_type",
    "parse_connection_operator",
    "safe_enum_convert",
    "extract_embedded_json_data",
]
