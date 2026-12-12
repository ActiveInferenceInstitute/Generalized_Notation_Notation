"""Syntax tree, format vocabulary and parse results shared by readers.

These declarations can be consumed without importing any parsing machinery.
"""

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Union

from gnn.types.definitions import ValidationResult


class GNNFormat(Enum):
    """Enumeration of all supported GNN formats."""

    MARKDOWN = "markdown"
    SCALA = "scala"
    LEAN = "lean"
    COQ = "coq"
    PYTHON = "python"
    BNF = "bnf"
    EBNF = "ebnf"
    ISABELLE = "isabelle"
    MAXIMA = "maxima"
    XML = "xml"
    PNML = "pnml"
    JSON = "json"
    PROTOBUF = "protobuf"
    YAML = "yaml"
    XSD = "xsd"
    ASN1 = "asn1"
    PKL = "pkl"
    ALLOY = "alloy"
    Z_NOTATION = "z_notation"
    TLA_PLUS = "tla_plus"
    AGDA = "agda"
    HASKELL = "haskell"
    PICKLE = "pickle"


class VariableType(Enum):
    """Types of variables in Active Inference."""

    HIDDEN_STATE = "hidden_state"
    OBSERVATION = "observation"
    ACTION = "action"
    POLICY = "policy"
    LIKELIHOOD_MATRIX = "likelihood_matrix"
    TRANSITION_MATRIX = "transition_matrix"
    PREFERENCE_VECTOR = "preference_vector"
    PRIOR_VECTOR = "prior_vector"


class DataType(Enum):
    """Data types for GNN variables."""

    CATEGORICAL = "categorical"
    CONTINUOUS = "continuous"
    BINARY = "binary"
    INTEGER = "integer"
    FLOAT = "float"
    COMPLEX = "complex"


class ConnectionType(Enum):
    """Types of connections between variables."""

    DIRECTED = "directed"
    UNDIRECTED = "undirected"
    CONDITIONAL = "conditional"
    BIDIRECTIONAL = "bidirectional"


# ================================
# AST NODE HIERARCHY
# ================================


@dataclass
class ASTNode:
    """Base class for all AST nodes."""

    node_type: str = ""
    source_location: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __post_init__(self) -> Any:
        """Normalize fields after dataclass initialization."""
        if not self.node_type:
            self.node_type = self.__class__.__name__

    def get_children(self) -> List["ASTNode"]:
        """Get all child nodes."""
        children: list[Any] = []
        for value in self.__dict__.values():
            if isinstance(value, ASTNode):
                children.append(value)
            elif isinstance(value, list):
                children.extend([item for item in value if isinstance(item, ASTNode)])
        return children

    def accept(self, visitor: "ASTVisitor") -> Any:
        """Accept a visitor for traversal."""
        return visitor.visit(self)


@dataclass
class Variable(ASTNode):
    """AST node for variable definitions."""

    name: str = ""
    var_type: VariableType = VariableType.HIDDEN_STATE
    dimensions: List[int] = field(default_factory=list)
    data_type: DataType = DataType.CATEGORICAL
    description: Optional[str] = None
    constraints: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> Any:
        """Normalize fields after dataclass initialization."""
        super().__post_init__()
        self.node_type = "Variable"


@dataclass
class Connection(ASTNode):
    """AST node for connections between variables."""

    source_variables: List[str] = field(default_factory=list)
    target_variables: List[str] = field(default_factory=list)
    connection_type: ConnectionType = ConnectionType.DIRECTED
    weight: Optional[float] = None
    annotation: Optional[str] = None
    description: Optional[str] = None

    def __post_init__(self) -> Any:
        """Normalize fields after dataclass initialization."""
        super().__post_init__()
        self.node_type = "Connection"


@dataclass
class Parameter(ASTNode):
    """AST node for parameter assignments."""

    name: str = ""
    value: Any = None
    type_hint: Optional[str] = None
    description: Optional[str] = None
    section: Optional[str] = None

    def __post_init__(self) -> Any:
        """Normalize fields after dataclass initialization."""
        super().__post_init__()
        self.node_type = "Parameter"


@dataclass
class Equation(ASTNode):
    """AST node for mathematical equations."""

    label: Optional[str] = None
    content: str = ""
    format: str = "latex"  # latex, mathml, ascii
    description: Optional[str] = None

    def __post_init__(self) -> Any:
        """Normalize fields after dataclass initialization."""
        super().__post_init__()
        self.node_type = "Equation"


@dataclass
class TimeSpecification(ASTNode):
    """AST node for time configuration."""

    time_type: str = "Static"  # "Static", "Dynamic"
    discretization: Optional[str] = None  # "DiscreteTime", "ContinuousTime"
    horizon: Optional[Union[int, str]] = None
    step_size: Optional[float] = None

    def __post_init__(self) -> Any:
        """Normalize fields after dataclass initialization."""
        super().__post_init__()
        self.node_type = "TimeSpecification"


@dataclass
class OntologyMapping(ASTNode):
    """AST node for ontology mappings."""

    variable_name: str = ""
    ontology_term: str = ""
    description: Optional[str] = None

    def __post_init__(self) -> Any:
        """Normalize fields after dataclass initialization."""
        super().__post_init__()
        self.node_type = "OntologyMapping"


@dataclass
class Section(ASTNode):
    """AST node for GNN sections."""

    section_name: str = ""
    content: List[ASTNode] = field(default_factory=list)
    raw_content: Optional[str] = None

    def __post_init__(self) -> Any:
        """Normalize fields after dataclass initialization."""
        super().__post_init__()
        self.node_type = "Section"


# ================================
# INTERNAL REPRESENTATION
# ================================


@dataclass
class GNNInternalRepresentation:
    """
    Unified internal representation for GNN models across all formats.

    This is the canonical representation that all parsers convert to
    and all serializers convert from.
    """

    # Core identification
    model_name: str
    version: str = "1.0"
    annotation: str = ""

    # Model structure
    variables: List[Variable] = field(default_factory=list)
    connections: List[Connection] = field(default_factory=list)
    parameters: List[Parameter] = field(default_factory=list)
    equations: List[Equation] = field(default_factory=list)
    time_specification: Optional[TimeSpecification] = None
    ontology_mappings: List[OntologyMapping] = field(default_factory=list)

    # Metadata
    source_format: Optional[GNNFormat] = None
    created_at: datetime = field(default_factory=datetime.now)
    modified_at: datetime = field(default_factory=datetime.now)
    checksum: Optional[str] = None

    # Extension points
    extensions: Dict[str, Any] = field(default_factory=dict)
    raw_sections: Dict[str, str] = field(default_factory=dict)

    # Timestamp fields ("created_at", "modified_at") that a reader took from
    # the source document. The others hold the parse clock, which serializers
    # omit unless asked to include timestamps.
    authored_timestamps: Set[str] = field(
        default_factory=set, compare=False, repr=False
    )

    def get_variables_by_type(self, var_type: VariableType) -> List[Variable]:
        """Get all variables of a specific type."""
        return [var for var in self.variables if var.var_type == var_type]

    def get_variable_by_name(self, name: str) -> Optional[Variable]:
        """Get a variable by name."""
        for var in self.variables:
            if var.name == name:
                return var
        return None

    def get_connections_for_variable(self, variable_name: str) -> List[Connection]:
        """Get all connections involving a specific variable."""
        connections: list[Any] = []
        for conn in self.connections:
            if (
                variable_name in conn.source_variables
                or variable_name in conn.target_variables
            ):
                connections.append(conn)
        return connections

    def get_parameter_by_name(self, name: str) -> Optional[Parameter]:
        """Get a parameter by name."""
        for param in self.parameters:
            if param.name == name:
                return param
        return None

    def validate_structure(self) -> List[str]:
        """Validate the internal structure and return any issues."""
        issues: list[Any] = []

        # Check required fields
        if not self.model_name:
            issues.append("Model name is required")

        # Check variable name uniqueness
        variable_names = [var.name for var in self.variables]
        if len(variable_names) != len(set(variable_names)):
            issues.append("Variable names must be unique")

        # Check connection references
        for conn in self.connections:
            for var_name in conn.source_variables + conn.target_variables:
                if not self.get_variable_by_name(var_name):
                    issues.append(f"Connection references unknown variable: {var_name}")

        # Check ontology mapping references
        for mapping in self.ontology_mappings:
            if not self.get_variable_by_name(mapping.variable_name):
                issues.append(
                    f"Ontology mapping references unknown variable: {mapping.variable_name}"
                )

        return issues

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""

        def serialize_obj(obj: Any) -> Any:
            """Helper to serialize objects with enums to dict."""
            if isinstance(obj, Enum):
                return obj.value
            elif hasattr(obj, "__dict__"):
                result: dict[Any, Any] = {}
                for key, value in obj.__dict__.items():
                    if isinstance(value, Enum):
                        result[key] = value.value
                    elif isinstance(value, list):
                        result[key] = [
                            serialize_obj(item)
                            if hasattr(item, "__dict__")
                            else item.value
                            if isinstance(item, Enum)
                            else item
                            for item in value
                        ]
                    elif isinstance(value, dict):
                        result[key] = {
                            k: serialize_obj(v)
                            if hasattr(v, "__dict__")
                            else v.value
                            if isinstance(v, Enum)
                            else v
                            for k, v in value.items()
                        }
                    elif hasattr(value, "__dict__"):
                        result[key] = serialize_obj(value)
                    else:
                        result[key] = value
                return result
            else:
                return obj

        result: dict[str, Any] = {
            "model_name": self.model_name,
            "version": self.version,
            "annotation": self.annotation,
            "variables": [serialize_obj(var) for var in self.variables],
            "connections": [serialize_obj(conn) for conn in self.connections],
            "parameters": [serialize_obj(param) for param in self.parameters],
            "equations": [serialize_obj(eq) for eq in self.equations],
            "time_specification": serialize_obj(self.time_specification)
            if self.time_specification
            else None,
            "ontology_mappings": [
                serialize_obj(mapping) for mapping in self.ontology_mappings
            ],
            "source_format": self.source_format.value if self.source_format else None,
            "created_at": self.created_at.isoformat(),
            "modified_at": self.modified_at.isoformat(),
            "checksum": self.checksum,
            "extensions": self.extensions,
            "raw_sections": self.raw_sections,
        }

        # Renderer-facing parameter views.
        if self.parameters:
            merged = {str(p.name).strip(): p.value for p in self.parameters if p.name}
            result["initialparameterization"] = merged
            result["model_parameters"] = merged

        return result


# ================================
# VISITOR PATTERN
# ================================


class ASTVisitor(ABC):
    """Abstract base class for AST visitors."""

    @abstractmethod
    def visit(self, node: ASTNode) -> Any:
        """Visit an AST node."""

    def visit_children(self, node: ASTNode) -> List[Any]:
        """Visit all children of a node."""
        return [child.accept(self) for child in node.get_children()]


# ================================
# PARSE RESULT
# ================================


class _UnspecifiedSuccess:
    """Sentinel for an omitted ``ParseResult.success`` argument."""

    __slots__ = ()

    def __repr__(self) -> str:
        """Render the sentinel readably in signatures and reprs."""
        return "<unspecified success>"


_UNSPECIFIED_SUCCESS: Any = _UnspecifiedSuccess()


@dataclass
class ParseResult:
    """Result of parsing a GNN specification.

    This is the single declaration of the public ``ParseResult`` shape. Every
    public path -- :mod:`gnn.parsers.common`, :mod:`gnn.parsers`,
    :mod:`gnn.parsers.unified_parser` and :mod:`gnn.types` (which re-exports
    this class from :mod:`gnn.types.syntax`) -- exposes this one class
    object, so the import a consumer chooses cannot change the success contract
    or the available attributes.

    ``model`` is ``None`` when the parse produced no model. The ``success``
    default keeps both historical constructor patterns:
    ``ParseResult()`` has no model and therefore reports ``False`` (the typed
    shape's contract), while ``ParseResult(model=...)`` reports ``True`` (the
    parser shape's contract) because it carries the parse product. Passing
    ``success`` explicitly always wins.
    """

    # ``None`` only for a result constructed without a model; every parser
    # binds a model at construction, so the fleet reads ``model`` directly.
    model: GNNInternalRepresentation = None  # type: ignore[assignment]
    success: bool = _UNSPECIFIED_SUCCESS
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    parse_time: Optional[float] = None
    source_file: Optional[str] = None
    validation_result: Optional["ValidationResult"] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Resolve the omitted ``success`` argument from ``model`` presence."""
        if self.success is _UNSPECIFIED_SUCCESS:
            self.success = self.model is not None

    def has_errors(self) -> bool:
        """Check if there are any errors."""
        return bool(self.errors)

    def has_warnings(self) -> bool:
        """Check if there are any warnings."""
        return bool(self.warnings)

    def add_error(self, error: str) -> Any:
        """Add an error to the result."""
        self.errors.append(error)
        self.success = False

    def add_warning(self, warning: str) -> Any:
        """Add a warning to the result."""
        self.warnings.append(warning)


# Existing pickles and the restricted binary reader identify these globals
# by their original public module. Keep that wire identity and re-export
# these exact objects in parsers.common. The allowlist is unchanged.
for _public_type in (
    GNNFormat,
    VariableType,
    DataType,
    ConnectionType,
    ASTNode,
    Variable,
    Connection,
    Parameter,
    Equation,
    TimeSpecification,
    OntologyMapping,
    Section,
    GNNInternalRepresentation,
    ASTVisitor,
    ParseResult,
):
    _public_type.__module__ = "gnn.parsers.common"
