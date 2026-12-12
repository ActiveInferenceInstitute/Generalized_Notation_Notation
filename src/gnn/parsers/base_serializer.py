"""GNN base (abstract) serializer.

Serializes GNN internal representations to base (abstract) format.

Comment emission
----------------
Authored prose (the model annotation, equations, parameter values) reaches
native comments through :func:`comment_lines` and :func:`block_comment_text`.
A line comment covers one physical line, so every line of the text carries the
comment prefix; a block comment must not contain its own opener or closer.
The embedded ``MODEL_DATA`` JSON goes through :func:`comment_safe_json`, which
escapes, inside JSON strings, every sequence that opens or closes a comment in
a supported target language. The comment text is documentation: the round-trip
value is the JSON payload, so neutralizing a delimiter in the comment loses
nothing.
"""

import json
import os
import re
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, cast

from .common import GNNInternalRepresentation
from .identifiers import (
    IDENTIFIER_MAP_KEY,
    IdentifierRule,
    identifier_map,
    model_names,
    reverse_identifier_map,
)

#: ``*`` next to ``/``, ``(`` or ``)`` forms ``/*``, ``*/``, ``(*`` or ``*)``.
_COMMENT_STAR = re.compile(r"(?<=[/(])\*|\*(?=[/)])")
#: ``-`` next to ``-``, ``{`` or ``}`` forms ``--``, ``{-`` or ``-}``.
_COMMENT_DASH = re.compile(r"(?<=[-{])-|-(?=[-}])")
#: One JSON escape sequence (``json.dumps`` output only uses escapes in strings).
_JSON_ESCAPE = re.compile(r"\\.")


def declared_shape(variable: Any) -> List[Any]:
    """Return a variable's declared axes: an ``int`` size or a size symbol.

    A symbolic axis (``s[n_states]``) keeps its symbol from the
    ``dimension_references`` constraint. GNN writes a scalar as ``[1]``
    (``t[1,type=int]``), so a single axis of size one is a scalar: ``[]``.
    """
    references = (getattr(variable, "constraints", None) or {}).get(
        "dimension_references"
    ) or []
    axes: List[Any] = []
    for index, size in enumerate(getattr(variable, "dimensions", None) or []):
        symbol = references[index] if index < len(references) else None
        if isinstance(symbol, str) and symbol:
            axes.append(symbol)
        elif isinstance(size, int):
            axes.append(int(size))
        else:
            text = str(size).strip()
            axes.append(int(text) if text.isdigit() else text)
    return [] if axes == [1] else axes


def named_shape(variable: Any, names: Mapping[str, str]) -> List[str]:
    """Render the declared axes with their target identifiers, in source order."""
    return [
        names[axis] if isinstance(axis, str) else str(axis)
        for axis in declared_shape(variable)
    ]


def _axis_symbols(model: GNNInternalRepresentation) -> set[str]:
    """Collect symbolic extents, including references to named variables."""
    return {
        axis
        for variable in model.variables
        for axis in declared_shape(variable)
        if isinstance(axis, str)
    }


def size_symbols(model: GNNInternalRepresentation) -> List[str]:
    """Return the symbolic axis sizes that are not themselves variables."""
    return sorted(_axis_symbols(model) - {v.name for v in model.variables})


def shape_identifiers(
    model: GNNInternalRepresentation, rule: IdentifierRule, *, taken: Iterable[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Allocate declarations and size symbols for shape-typed carriers.

    A variable declaration and an axis of the same name need separate
    bindings, e.g. a Haskell data type cannot also be a type-level Nat.
    Keep one independent size name per such symbol, without asserting that
    the variable has a particular value.
    """
    symbols = sorted(_axis_symbols(model))
    reserved = list(taken)
    names = identifier_map(
        [*model_names(model, parameters=True), *symbols], rule, taken=reserved
    )
    shared = set(symbols) & {v.name for v in model.variables}
    aliases = identifier_map(shared, rule, taken=[*reserved, *names.values()])
    return names, {symbol: aliases.get(symbol, names[symbol]) for symbol in symbols}


#: Model timestamp fields a serialization may write.
TIMESTAMP_FIELDS = ("created_at", "modified_at")


def source_date_epoch() -> Optional[datetime]:
    """Return ``SOURCE_DATE_EPOCH`` as a UTC datetime, or ``None`` when unset.

    Raises:
        ValueError: The variable is set but is not a non-negative integer
            number of seconds, as the reproducible-builds convention requires.
    """
    value = os.environ.get("SOURCE_DATE_EPOCH")
    if value is None or value == "":
        return None
    if not value.isdigit():
        raise ValueError(
            f"SOURCE_DATE_EPOCH must be a non-negative integer, got {value!r}"
        )
    return datetime.fromtimestamp(int(value), tz=UTC)


def break_comment_tokens(text: str, tokens: Iterable[str]) -> str:
    """Insert a space inside every occurrence of each multi-character token.

    ``*/`` becomes ``* /`` and ``--`` becomes ``- -``; the loop handles
    overlapping runs such as ``---``.
    """
    for token in tokens:
        while token in text:
            text = text.replace(token, f"{token[0]} {token[1:]}")
    return text


def comment_lines(
    text: str, prefix: str, *, forbidden: Iterable[str] = ()
) -> List[str]:
    """Return ``text`` as line comments with ``prefix`` on every physical line.

    ``forbidden`` names tokens that end the comment inside a line (ASN.1 ends
    a ``--`` comment at the next ``--``); they are broken with a space.
    """
    lines = break_comment_tokens(text, tuple(forbidden)).splitlines()
    return [f"{prefix}{line}".rstrip() for line in lines]


def block_comment_text(text: str, opener: str, closer: str) -> str:
    """Return ``text`` with ``opener`` and ``closer`` broken so it stays inside."""
    return break_comment_tokens(text, (opener, closer))


def comment_safe_json(data: Any, *, escape_quotes: bool = False) -> str:
    """Serialize ``data`` as compact JSON that cannot open or close a comment.

    ``json.dumps`` writes ``*``, ``/``, ``(``, ``)`` and ``--`` only inside
    strings, so replacing a ``*`` or ``-`` that would form ``/*``, ``*/``,
    ``(*``, ``*)``, ``{-``, ``-}`` or ``--`` with its ``\\u`` escape keeps the
    JSON value unchanged. ``escape_quotes`` also writes an escaped quote as
    ``\\u0022``: Coq-style comments read string literals, and ``\\"`` is not a
    quote escape there.
    """
    text = json.dumps(data, separators=(",", ":"))
    if escape_quotes:
        text = _JSON_ESCAPE.sub(
            lambda match: "\\u0022" if match.group(0) == '\\"' else match.group(0),
            text,
        )
    text = _COMMENT_STAR.sub(r"\\u002a", text)
    return _COMMENT_DASH.sub(r"\\u002d", text)


class BaseGNNSerializer(ABC):
    """Base class for all GNN serializers with common utility methods.

    Serializations are deterministic by default: the same model gives the same
    bytes. A timestamp a reader took from the source document
    (``model.authored_timestamps``) is model data and is always written. The
    parse clock (``created_at`` / ``modified_at`` of a model parsed from a
    source without them) and a generation time are written only when
    ``include_timestamps`` is true; ``SOURCE_DATE_EPOCH`` then replaces them.
    """

    def __init__(self, *, include_timestamps: bool = False) -> None:
        """Initialize the instance.

        Args:
            include_timestamps: Also write parse-clock and generation
                timestamps, which make the output differ between runs.
        """
        self.format_name = self.__class__.__name__.replace("Serializer", "").lower()
        self.include_timestamps = include_timestamps

    def _timestamps(self, model: GNNInternalRepresentation) -> Dict[str, str]:
        """Return the model timestamps this serialization writes, as ISO text."""
        authored: set[str] = getattr(model, "authored_timestamps", set())
        epoch = source_date_epoch() if self.include_timestamps else None
        stamps: Dict[str, str] = {}
        for name in TIMESTAMP_FIELDS:
            value = getattr(model, name, None)
            if name not in authored:
                if not self.include_timestamps:
                    continue
                value = epoch or value
            if value is not None:
                stamps[name] = value.isoformat()
        return stamps

    def _generated_at(self) -> Optional[str]:
        """Return the generation time to write, or ``None`` by default."""
        if not self.include_timestamps:
            return None
        return (source_date_epoch() or datetime.now()).isoformat()

    @abstractmethod
    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Serialize the GNN model to string format."""

    def serialize_to_file(
        self, model: GNNInternalRepresentation, file_path: str
    ) -> None:
        """Serialize model to file."""
        content = self.serialize(model)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)

    def _serialize_time_spec(self, time_spec: Any) -> Dict[str, Any]:
        """Serialize TimeSpecification object to dict."""
        if not time_spec:
            return {}

        return {
            "time_type": getattr(time_spec, "time_type", "Static"),
            "discretization": getattr(time_spec, "discretization", None),
            "horizon": getattr(time_spec, "horizon", None),
            "step_size": getattr(time_spec, "step_size", None),
            **(
                {"metadata": time_spec.metadata}
                if getattr(time_spec, "metadata", None)
                else {}
            ),
        }

    def _serialize_ontology_mappings(self, mappings: Any) -> List[Any]:
        """Serialize ontology mappings to list of dicts."""
        if not mappings:
            return []

        result: list[Any] = []
        for mapping in mappings:
            if hasattr(mapping, "variable_name"):
                result.append(
                    {
                        "variable_name": mapping.variable_name,
                        "ontology_term": mapping.ontology_term,
                        "description": mapping.description,
                    }
                )
            else:
                result.append(str(mapping))
        return result

    def _create_embedded_model_data(
        self,
        model: GNNInternalRepresentation,
        identifiers: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        """Create complete model data dict for embedding in format-specific comments.

        Args:
            model: The model to embed; its fields keep the GNN names.
            identifiers: GNN name -> identifier emitted in the native code.
                Changed spellings are recorded under ``identifier_map``
                (emitted -> GNN name) for tools that read the native code.
        """
        renamed = reverse_identifier_map(identifiers or {})
        # Format overrides control the spelling of an absent time specification.
        # Preserve authored declarations even when an override emits only scalars.
        time_spec = self._serialize_time_spec(model.time_specification)
        if metadata := getattr(model.time_specification, "metadata", None):
            time_spec["metadata"] = metadata
        return {
            "model_name": model.model_name,
            "version": model.version,
            "annotation": model.annotation,
            **({"checksum": model.checksum} if model.checksum is not None else {}),
            **({"extensions": model.extensions} if model.extensions else {}),
            **({IDENTIFIER_MAP_KEY: renamed} if renamed else {}),
            "variables": [
                {
                    "name": var.name,
                    "var_type": var.var_type.value
                    if hasattr(var.var_type, "value")
                    else "hidden_state",
                    "data_type": var.data_type.value
                    if hasattr(var.data_type, "value")
                    else "categorical",
                    "dimensions": var.dimensions,
                    "description": var.description,
                    **({"constraints": var.constraints} if var.constraints else {}),
                }
                for var in model.variables
            ],
            "connections": [
                {
                    "annotation": getattr(conn, "annotation", None),
                    "source_variables": conn.source_variables,
                    "target_variables": conn.target_variables,
                    "connection_type": conn.connection_type.value
                    if hasattr(conn.connection_type, "value")
                    else "directed",
                    "weight": conn.weight,
                    "description": conn.description,
                }
                for conn in model.connections
            ],
            "parameters": [
                {
                    "name": param.name,
                    "value": param.value,
                    "type_hint": param.type_hint,
                    "description": param.description,
                    **({"section": param.section} if param.section is not None else {}),
                    **({"metadata": param.metadata} if param.metadata else {}),
                }
                for param in model.parameters
            ],
            "equations": [
                {
                    "label": eq.label,
                    "content": eq.content,
                    "format": eq.format,
                    "description": eq.description,
                }
                for eq in model.equations
            ],
            "time_specification": time_spec,
            "ontology_mappings": self._serialize_ontology_mappings(
                model.ontology_mappings
            ),
        }

    def _get_embedded_comment_prefix(self, format_name: str) -> str:
        """Get the comment prefix for embedding data in different formats."""
        comment_prefixes: dict[str, Any] = {
            "json": "// MODEL_DATA: ",
            "xml": "<!-- MODEL_DATA: ",
            "yaml": "# MODEL_DATA: ",
            "scala": "// MODEL_DATA: ",
            "python": "# MODEL_DATA: ",
            "lean": "-- MODEL_DATA: ",
            "coq": "(* MODEL_DATA: ",
            "alloy": "/* MODEL_DATA: ",
            "asn1": "-- MODEL_DATA: ",
            "protobuf": "// MODEL_DATA: ",
            "haskell": "-- MODEL_DATA: ",
            "isabelle": "(* MODEL_DATA: ",
            "maxima": "/* MODEL_DATA: ",
            "tla": "\\* MODEL_DATA: ",
            "agda": "-- MODEL_DATA: ",
            "z_notation": "%% MODEL_DATA: ",
            "bnf": "; MODEL_DATA: ",
            "ebnf": "(* MODEL_DATA: ",
        }
        return cast("str", comment_prefixes.get(format_name.lower(), "# MODEL_DATA: "))

    def _get_embedded_comment_suffix(self, format_name: str) -> str:
        """Get the comment suffix for embedding data in different formats."""
        comment_suffixes: dict[str, Any] = {
            "xml": " -->",
            "coq": " *)",
            "alloy": " */",
            "isabelle": " *)",
            "maxima": " */",
            "ebnf": " *)",
        }
        return cast("str", comment_suffixes.get(format_name.lower(), ""))

    def _add_embedded_model_data(
        self,
        content: str,
        model: GNNInternalRepresentation,
        identifiers: Optional[Mapping[str, str]] = None,
    ) -> str:
        """Add embedded model data to serialized content for round-trip fidelity."""
        model_data = self._create_embedded_model_data(model, identifiers)
        json_data = comment_safe_json(model_data)

        prefix = self._get_embedded_comment_prefix(self.format_name)
        suffix = self._get_embedded_comment_suffix(self.format_name)

        comment_line = f"{prefix}{json_data}{suffix}"

        # Add the comment at the end of the content
        return content + "\n\n" + comment_line + "\n"
