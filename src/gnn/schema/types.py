"""Structured declarations and diagnostics for the lightweight schema parser."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Literal, NamedTuple, Optional, Union

if TYPE_CHECKING:
    from gnn.types.definitions import GNNVariable as DefinitionGNNVariable


class GNNObjectValidation(NamedTuple):
    """Validation errors and the checks that produced them."""

    mode: Literal["draft-2020-12", "required-keys"]
    errors: list[str]


@dataclass
class GNNParseError:
    """Structured parse error with code, line number, and human-readable message."""

    code: str  # e.g. GNN-E001
    message: str
    line: Optional[int] = None
    file: Optional[str] = None
    severity: str = "error"  # "error" or "warning"

    def __str__(self) -> str:
        """Return the string representation."""
        loc = f":{self.line}" if self.line else ""
        src = f" [{self.file}{loc}]" if self.file else ""
        return f"[{self.code}] {self.message}{src}"


@dataclass
class GNNConnectionEdge:
    """A parsed connection/edge between two state-space variables."""

    source: str
    target: str
    directed: bool  # True for '>', False for '-'
    label: Optional[str] = None
    line: Optional[int] = None


@dataclass
class GNNVariable:
    """One ``StateSpaceBlock`` declaration as read by the schema line parser.

    This is the line-level record behind ``gnn validate``, the LSP and the
    watcher: raw dimension tokens, the ``type=`` text and its source line.
    The canonical model-level variable (the one ``ParsedGNN.variables``
    holds and ``gnn.types`` exports) is
    :class:`gnn.types.definitions.GNNVariable`; convert with
    :meth:`to_definition`.
    """

    name: str
    dimensions: List[str]  # can be ints or symbolic names
    dtype: str = "float"
    default: Optional[str] = None
    line: Optional[int] = None

    def to_definition(self) -> "DefinitionGNNVariable":
        """Return the canonical :class:`gnn.types.definitions.GNNVariable`.

        Numeric dimension tokens become ints, symbolic ones stay strings;
        ``dtype`` becomes ``data_type``, ``line`` becomes ``line_number`` and
        a ``default=`` value is kept in ``format_specific_metadata``.
        """
        from gnn.types.definitions import GNNVariable as Definition

        dimensions: List[Union[int, str]] = []
        for token in self.dimensions:
            text = str(token).strip()
            dimensions.append(int(text) if text.lstrip("-").isdigit() else text)
        metadata: Dict[str, Any] = {}
        if self.default is not None:
            metadata["default"] = self.default
        return Definition(
            name=self.name,
            dimensions=dimensions,
            data_type=self.dtype,
            line_number=self.line,
            format_specific_metadata=metadata,
        )
