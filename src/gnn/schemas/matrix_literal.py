"""The one reader for GNN matrix literals (standard library only).

``parse_matrix_literal`` is the value parser behind ``InitialParameterization``
matrices for the Markdown parser, ``gnn.extract`` and the ``gnn.schema``
dimension check, so a literal has one meaning wherever it is read.

Grammar
=======

- Parentheses, brackets and inner braces all delimit a list: ``(a, b)``,
  ``[a, b]`` and ``{{a, b}}`` hold the same vector. ``;`` separates rows like
  ``,``.
- Braces delimit the value. ``{a, b}`` is the vector ``[a, b]``. When the
  braces hold exactly one bracketed literal and no trailing comma, they only
  delimit it: ``{(a, b)}`` is the vector ``[a, b]`` and
  ``{((a, b), (c, d))}`` the 2x2 matrix. A trailing comma keeps the outer
  axis: ``{(a, b),}`` is the 1x2 matrix ``[[a, b]]``.
- ``#`` starts a comment that runs to the end of the line. Braces holding
  nothing (``{}``) are the empty list.
- Entries are ``int`` or ``float`` literals. Anything else (names, strings,
  booleans, mappings) raises :class:`MatrixLiteralError` so callers can apply
  their own handling for non-numeric values.

Declarations
============

With ``declared_shape`` the reading follows the ``StateSpaceBlock``
declaration where the literal alone is ambiguous: leading singleton axes are
added or removed so a declared vector stays a vector and a declared 1xN
matrix stays a matrix. A declaration ending in singleton axes, such as the
column vector ``D[3,1]``, also accepts the shape without them (``[3]``). The
values themselves are never reordered or transposed, and a literal whose
element count or layout contradicts its declaration is returned as written;
:func:`declared_shape_agrees` reports such contradictions.

Evaluation goes through ``gnn.utils.runtime_safety.safe_eval`` with the
matrix length bound, so the length and nesting-depth guards apply.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from gnn.utils.runtime_safety.safe_eval import (
    DEFAULT_MAX_LEN,
    MATRIX_MAX_LEN,
    safe_literal_eval,
)

__all__ = [
    "MatrixLiteralError",
    "bare_parameter_label",
    "declared_shape_agrees",
    "declared_shape_aliases",
    "conform_to_declaration",
    "format_shape",
    "literal_shape",
    "numeric_declared_shape",
    "parse_matrix_literal",
    "strip_literal_comments",
]

_DELIMITERS = str.maketrans({"(": "[", ")": "]", "{": "[", "}": "]", ";": ","})

Shape = tuple[int, ...]


def bare_parameter_label(text: str) -> str | None:
    """Read an unquoted option name outside a matrix, without evaluating it.

    Restrict this fallback to one identifier. Expressions, numeric errors,
    missing values and boolean literals belong to the caller's other paths.
    """
    label = text.partition("#")[0].strip()
    if not (0 < len(label) <= DEFAULT_MAX_LEN and label.isidentifier()):
        return None
    if label.lower() in {"true", "false", "null", "none", "nan", "inf", "infinity"}:
        return None
    return label


class MatrixLiteralError(ValueError):
    """The text is not a numeric GNN matrix literal."""


def strip_literal_comments(text: str) -> str:
    """Return ``text`` with each line's ``#`` comment removed."""
    return "\n".join(line.split("#", 1)[0] for line in text.split("\n"))


def _as_numeric_lists(value: Any) -> Any:
    """Return ``value`` with tuples as lists, or raise for a non-numeric entry."""
    if isinstance(value, (list, tuple)):
        return [_as_numeric_lists(item) for item in value]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MatrixLiteralError(
            f"matrix literal entry {value!r} is not an int or float"
        )
    return value


def literal_shape(value: Any) -> Shape | None:
    """Return the shape of nested lists, ``()`` for a scalar, ``None`` if ragged."""
    if not isinstance(value, (list, tuple)):
        return ()
    if not value:
        return (0,)
    shapes = [literal_shape(item) for item in value]
    first = shapes[0]
    if first is None or any(shape != first for shape in shapes[1:]):
        return None
    return (len(value), *first)


def format_shape(shape: Sequence[int] | None) -> str:
    """Format a shape for diagnostics (``2x3``, ``scalar`` or ``ragged``)."""
    if shape is None:
        return "ragged"
    return "x".join(str(axis) for axis in shape) if shape else "scalar"


def numeric_declared_shape(dimensions: Sequence[Any]) -> Shape | None:
    """Return integer declared dimensions, or ``None`` when any is symbolic."""
    shape: list[int] = []
    for dimension in dimensions:
        if isinstance(dimension, bool):
            return None
        if isinstance(dimension, int):
            shape.append(dimension)
            continue
        text = str(dimension).strip()
        if not text or not text.lstrip("+-").isdigit():
            return None
        shape.append(int(text))
    return tuple(shape) if shape else None


def declared_shape_aliases(declared_shape: Sequence[int]) -> tuple[Shape, ...]:
    """Return the shapes a declaration accepts as written.

    The declaration itself, and, when it ends in singleton axes after a
    non-singleton one (``[3,1]``, ``[2,2,1]``), the same shape without them.
    ``[1,3]`` and ``[1,1]`` have no alias: a declared 1xN matrix stays a matrix.
    """
    declared = tuple(int(axis) for axis in declared_shape)
    stripped = declared
    while len(stripped) > 1 and stripped[-1] == 1:
        stripped = stripped[:-1]
    if stripped != declared and stripped[-1] != 1:
        return (declared, stripped)
    return (declared,)


def _leading_ones(shape: Sequence[int]) -> int:
    count = 0
    for axis in shape:
        if axis != 1:
            break
        count += 1
    return count


def conform_to_declaration(value: Any, declared_shape: Sequence[int]) -> Any:
    """Add or remove leading singleton axes so ``value`` matches its declaration.

    Returns ``value`` unchanged when it already has a declared shape, when it
    is a scalar or ragged, or when no leading-axis change reaches a declared
    shape (a genuine contradiction, left for :func:`declared_shape_agrees`).
    """
    if not isinstance(value, list):
        return value
    shape = literal_shape(value)
    if shape is None:
        return value
    targets = declared_shape_aliases(declared_shape)
    if shape in targets:
        return value
    core = value
    core_shape = shape
    while core_shape and core_shape[0] == 1:
        core = core[0]
        core_shape = core_shape[1:]
    for target in targets:
        lead = _leading_ones(target)
        if core_shape == target[lead:]:
            for _ in range(lead):
                core = [core]
            return core
    return value


def declared_shape_agrees(
    shape: Sequence[int] | None, declared_shape: Sequence[int]
) -> bool:
    """Return whether a value shape satisfies its declared dimensions.

    Accepted: the declared shape, its alias without trailing singleton axes
    (see :func:`declared_shape_aliases`), a scalar for a declaration whose
    axes are all 1 (``t[1]`` with ``t=0``), and for a rank-three declaration
    ``[next, previous, action]`` the action-major layout
    ``[action, next, previous]``. A ragged value never agrees.
    """
    if shape is None:
        return False
    actual = tuple(shape)
    declared = tuple(int(axis) for axis in declared_shape)
    if actual in declared_shape_aliases(declared):
        return True
    if not actual and all(axis == 1 for axis in declared):
        return True
    return len(declared) == 3 and actual == (declared[2], declared[0], declared[1])


def parse_matrix_literal(text: str, declared_shape: Sequence[int] | None = None) -> Any:
    """Parse one GNN matrix literal into nested lists of numbers.

    Args:
        text: The literal, usually braced (``{(0.9, 0.1), (0.2, 0.8)}``), with
            optional newlines and ``#`` comments. Bracketed (``[[1, 0]]``)
            and parenthesised literals are read the same way without the
            brace rules.
        declared_shape: Integer dimensions declared for the variable, used to
            resolve leading singleton axes (see the module docstring).

    Returns:
        Nested ``list`` values of ``int``/``float`` entries; a bare number
        returns that number.

    Raises:
        MatrixLiteralError: Empty text, a non-numeric entry, a mapping, or text
            that is not a literal (empty braces are the empty list). Also
            raised when the length or nesting guards refuse the literal.
    """
    body = strip_literal_comments(text).strip()
    if not body:
        raise MatrixLiteralError("empty matrix literal")
    braced = body.startswith("{") and body.endswith("}")
    trailing_comma = False
    if braced:
        inner = body[1:-1].strip()
        if not inner:
            return []
        trailing_comma = inner.endswith(",")
        literal = "[" + inner.translate(_DELIMITERS) + "]"
    else:
        literal = body.translate(_DELIMITERS)
    try:
        evaluated = safe_literal_eval(literal, max_len=MATRIX_MAX_LEN)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as exc:
        raise MatrixLiteralError(f"not a matrix literal: {exc}") from exc
    value = _as_numeric_lists(evaluated)
    if braced and not trailing_comma and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if declared_shape is not None:
        value = conform_to_declaration(value, declared_shape)
    return value
