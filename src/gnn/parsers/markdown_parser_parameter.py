"""
GNN Markdown Parser — Parameter and Matrix Parsing Mixin

Parameter assignment, matrix value, and value parsing helpers extracted from markdown_parser.py.
Provides parsing for the standard GNN Markdown format; the reference parser implementation
that other formats can use as a model.
"""

import json
import logging
import math
import re
from collections.abc import Sequence
from typing import Any, Optional

from gnn.parsers.line_grammar import split_inline_comment
from gnn.schemas.matrix_literal import (
    MatrixLiteralError,
    parse_matrix_literal,
    strip_literal_comments,
)
from gnn.utils.runtime_safety.safe_eval import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_LEN,
    MATRIX_MAX_LEN,
    safe_literal_eval,
)

from .common import (
    Parameter,
    ParseError,
    normalize_variable_name,
)

logger = logging.getLogger(__name__)
_NUMERIC_SEQUENCE = re.compile(r"[\s0-9eE+.,;()\[\]-]+")

# Rejected JSON metadata arrays historically retain opaque fragments (issue
# 410). Never use that recovery for a bare GNN label or a numeric token.
_JSON_METADATA = re.compile(
    r'(?:[\s,\[\]{}:]++|\b(?:true|false|null)\b|"(?:[^"\\]++|\\.)*+")++'
)


class _InvalidParameter(ValueError):
    """A recognized parameter error that must not be recovered as text."""


def _check_finite(value: Any) -> None:
    """Check numbers in bounded literals without coercing labels or integers."""
    if isinstance(value, (float, complex)):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise _InvalidParameter("parameter value must be finite")
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_finite(key)
            _check_finite(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            _check_finite(item)


def _sequence_items(literal: str) -> list[str]:
    """Split one bounded container, ignoring commas inside labels and children.

    Check the entire spelling before descending so a child cannot reset
    the depth or length budget.
    """
    if len(literal) > DEFAULT_MAX_LEN:
        raise _InvalidParameter(f"literal exceeds {DEFAULT_MAX_LEN} characters")
    if "#" in literal:
        literal = "\n".join(
            split_inline_comment(line, at_any_depth=True)[0]
            for line in literal.splitlines()
        )
    closing = {"(": ")", "[": "]", "{": "}"}
    if not literal or literal[-1] != closing.get(literal[0]):
        raise _InvalidParameter("mismatched parameter delimiters")
    separators = ",;" if literal[0] == "{" else ","
    stack: list[str] = []
    quote = ""
    escaped = False
    start = 1
    items: list[str] = []
    for index in range(1, len(literal) - 1):
        char = literal[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in "\"'" and not literal[index - 1].isalnum():
            quote = char
        elif char in closing:
            # The outer delimiter already consumes one level.
            if len(stack) + 1 >= DEFAULT_MAX_DEPTH:
                raise _InvalidParameter(
                    f"literal exceeds nesting depth {DEFAULT_MAX_DEPTH}"
                )
            stack.append(closing[char])
        elif char in ")]}":
            if not stack or stack.pop() != char:
                raise _InvalidParameter("mismatched parameter delimiters")
        elif char in separators and not stack:
            items.append(literal[start:index].strip())
            start = index + 1
    if stack or quote:
        raise _InvalidParameter("unterminated parameter literal")
    items.append(literal[start:-1].strip())
    return [item for item in items if item]


def _braced_trailing_comma(value_str: str) -> bool:
    """Return whether a ``{...}`` literal ends with a comma before its brace."""
    body = value_str.strip()
    if not (body.startswith("{") and body.endswith("}")):
        return False
    lines = body[1:-1].split("\n")
    uncommented = "\n".join(
        split_inline_comment(line, at_any_depth=True)[0] for line in lines
    )
    return uncommented.rstrip().endswith(",")


class ParameterParsingMixin:
    """Mixin providing parameter and matrix parsing helpers.

    Public surface: _parse_parameter_assignment, _parse_parameter_value,
    _parse_matrix_rows, _parse_matrix_row, _parse_single_value.

    All methods are self-contained within this mixin — no host-class methods are
    called. Host classes (e.g. MarkdownGNNParser) inherit this mixin solely for
    namespace consolidation; no duck-typing contract is required from the host.
    """

    @staticmethod
    def _split_inline_comment(line: str) -> tuple[str, Optional[str]]:
        """Split a value at its first ``#`` outside brackets or quotes.

        Delegates to :func:`gnn.parsers.line_grammar.split_inline_comment`.
        """
        return split_inline_comment(line)

    def _parse_parameter_assignment(
        self,
        line: str,
        declared_shapes: Optional[dict[str, tuple[int, ...]]] = None,
    ) -> Optional[Parameter]:
        """Parse a single parameter assignment line.

        ``declared_shapes`` maps variable names to their integer
        ``StateSpaceBlock`` dimensions; a matrix literal assigned to a
        declared name is read against that declaration.
        """
        try:
            # Extract a leading inline comment (''#'' is the parser-wide
            # comment delimiter; ''###'' was a nonstandard former marker).
            line, comment = self._split_inline_comment(line)

            # Split by first '='
            if "=" not in line:
                return None

            name, value_str = line.split("=", 1)
            name = name.strip()
            value_str = value_str.strip()

            # Parse value
            declared = (declared_shapes or {}).get(normalize_variable_name(name))
            value = self._parse_parameter_value(value_str, declared)

            metadata = {}
            if value_str.startswith("{") and isinstance(value, list):
                metadata["markdown_braced_matrix"] = True
                if _braced_trailing_comma(value_str):
                    # ``{(a,b),}`` is a 1xN matrix to the extractor while
                    # ``{(a,b)}`` is a vector; both parse to the same list
                    # here, so record the spelling for the serializer.
                    metadata["markdown_trailing_comma"] = True
            if value_str.startswith("[") and isinstance(value, list):
                # ``[1, 2]`` and a bare ``1,2`` read back differently (list vs
                # tuple); record the bracket spelling for the serializer.
                metadata["markdown_bracket_list"] = True
            return Parameter(
                name=name, value=value, description=comment, metadata=metadata
            )

        except _InvalidParameter as exc:
            raise ParseError(f"GNN-E006: invalid parameter {name!r}: {exc}") from exc
        except Exception as e:
            logger.warning(f"Failed to parse parameter assignment '{line}': {e}")
            return None

    def _parse_parameter_value(
        self, value_str: str, declared_shape: Optional[Sequence[int]] = None
    ) -> Any:
        """Validate numbers from every path, including Python and JSON literals."""
        value = self._parse_parameter_literal(value_str, declared_shape)
        _check_finite(value)
        return value

    def _parse_parameter_literal(
        self, value_str: str, declared_shape: Optional[Sequence[int]]
    ) -> Any:
        """Parse a parameter value string.

        Numeric braced literals go through
        :func:`gnn.schemas.matrix_literal.parse_matrix_literal`, which reads
        them against ``declared_shape`` when one is given.
        """
        value_str = value_str.strip()
        sequence = value_str.startswith("[") and value_str.endswith("]")
        numeric_sequence = sequence and _NUMERIC_SEQUENCE.fullmatch(
            strip_literal_comments(value_str)
        )
        if numeric_sequence and len(value_str) > MATRIX_MAX_LEN:
            raise ValueError("parameter sequence exceeds the matrix literal limit")

        try:
            # Handle GNN matrix format: A={ (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0) }
            if value_str.startswith("{") and value_str.endswith("}"):
                if ":" in value_str or value_str == "{}":
                    try:
                        mapping = safe_literal_eval(value_str)
                    except (ValueError, SyntaxError):
                        pass
                    else:
                        if isinstance(mapping, dict):
                            return mapping
                # Remove comments from the string
                lines = value_str.split("\n")
                cleaned_lines: list[Any] = []
                for line in lines:
                    line = split_inline_comment(line, at_any_depth=True)[0]
                    if line:
                        cleaned_lines.append(line)

                # Reconstruct the value string without comments
                cleaned_value = " ".join(cleaned_lines)

                # Handle matrix format: { (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0) }
                if cleaned_value.startswith("{") and cleaned_value.endswith("}"):
                    inner = cleaned_value[1:-1].strip()
                    try:
                        # The one matrix-literal reader, shared with
                        # gnn.extract and the gnn.schema dimension check.
                        return parse_matrix_literal(cleaned_value, declared_shape)
                    except MatrixLiteralError as exc:
                        logger.debug("Not a numeric matrix literal: %s", exc)

                    # Non-numeric rows (names, strings, booleans)
                    rows = self._parse_matrix_rows(inner)

                    # Parse each row
                    matrix: list[Any] = []
                    for row in rows:
                        row = row.strip()
                        parsed_row = self._parse_matrix_row(row)
                        if parsed_row is None:
                            # Never drop a row silently: the value is kept
                            # as text by the fallback below instead.
                            raise ValueError(f"unparseable matrix row {row[:40]!r}")
                        matrix.append(parsed_row)

                    return matrix

            # Try to evaluate as Python literal (bounded against DoS).
            if numeric_sequence:
                return parse_matrix_literal(value_str, declared_shape)
            return safe_literal_eval(value_str)

        except _InvalidParameter:
            # A rejected mixed matrix cell must never fall back to text.
            raise
        except (ValueError, SyntaxError):
            # Handle other formats

            if sequence:
                try:
                    # The guard-only spelling changes no lengths or brackets.
                    # Reuse the existing length/depth limits before JSON parsing;
                    # decode the untouched source to retain quoted text exactly.
                    guarded = safe_literal_eval(
                        value_str.replace("true", "True").replace("false", "False")
                    )
                    _check_finite(guarded)
                    pending = [guarded]
                    while pending:
                        item = pending.pop()
                        if isinstance(item, dict):
                            raise ValueError(
                                "JSON array mappings retain existing handling"
                            )
                        if isinstance(item, list):
                            pending.extend(item)
                    return json.loads(value_str)
                except _InvalidParameter:
                    raise
                except (ValueError, SyntaxError) as exc:
                    logger.debug("JSON array retains existing value handling: %s", exc)

            # Matrix format: {(1,2,3);(4,5,6)}
            if (
                value_str.startswith("{")
                and value_str.endswith("}")
                and ";" in value_str
            ):
                inner = value_str[1:-1]
                rows = inner.split(";")
                matrix = []
                for row in rows:
                    row = row.strip("()")
                    if row:
                        row_values = [
                            float(x.strip()) for x in row.split(",") if x.strip()
                        ]
                        matrix.append(row_values)
                return matrix

            if sequence or (value_str.startswith("(") and value_str.endswith(")")):
                if (
                    sequence
                    and len(value_str) <= MATRIX_MAX_LEN
                    and _JSON_METADATA.fullmatch(value_str)
                ):
                    # Preserve the existing non-recursive JSON recovery.
                    values = [
                        self._parse_single_value(token)
                        for token in value_str[1:-1].split(",")
                        if token.strip()
                    ]
                else:
                    items = _sequence_items(value_str)
                    values = [self._parse_sequence_item(token) for token in items]
                return values if sequence else tuple(values)

            return self._parse_single_value(value_str)

    def _parse_sequence_item(self, token: str) -> Any:
        """Read a child without applying the parent matrix's declared shape."""
        if token.startswith(("(", "[", "{")):
            return self._parse_parameter_value(token)
        return self._parse_single_value(token)

    def _parse_matrix_rows(self, inner: str) -> list[str]:
        """Group complete rows before parsing any of their child values."""
        return _sequence_items("{" + inner + "}")

    def _parse_matrix_row(self, row: str) -> list[Any] | None:
        """Keep every matrix axis as a list, including nested tuple rows."""
        row = row.strip()
        if not row.startswith(("(", "[", "{")) or not row.endswith((")", "]", "}")):
            return None
        values: list[Any] = []
        for item in _sequence_items(row):
            if item.startswith("{") and (":" in item or item == "{}"):
                try:
                    mapping = safe_literal_eval(item)
                except (ValueError, SyntaxError):
                    pass
                else:
                    if isinstance(mapping, dict):
                        values.append(mapping)
                        continue
            if item.startswith(("(", "[", "{")):
                child = self._parse_matrix_row(item)
                if child is None:
                    return None
                values.append(child)
            else:
                # A missing comma in (0.5 0.5) is not a single text cell.
                quoted = len(item) >= 2 and item[0] == item[-1] and item[0] in "\"'"
                if not quoted and any(char.isspace() for char in item):
                    return None
                values.append(self._parse_sequence_item(item))
        return values

    def _parse_single_value(self, value_str: str) -> Any:
        """Parse a single value."""
        value_str = value_str.strip()

        # Boolean
        if value_str.lower() in ["true", "false"]:
            return value_str.lower() == "true"

        # String (remove quotes if present)
        if value_str.startswith('"') and value_str.endswith('"'):
            return value_str[1:-1]
        elif value_str.startswith("'") and value_str.endswith("'"):
            return value_str[1:-1]

        # Keep integral cells exact. Scientific notation can omit the
        # decimal point, even in a row containing unquoted labels.
        try:
            return int(value_str)
        except ValueError:
            pass
        try:
            number = float(value_str)
        except ValueError:
            return value_str
        _check_finite(number)
        return number
