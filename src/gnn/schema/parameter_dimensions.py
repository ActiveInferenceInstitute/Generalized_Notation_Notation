"""Parameter assignment parsing and declaration-shape diagnostics.

Values are read with :func:`gnn.schemas.matrix_literal.parse_matrix_literal`,
the reader the Markdown parser and ``gnn.extract`` use, and compared with
:func:`gnn.schemas.matrix_literal.declared_shape_agrees`. This lightweight
boundary preserves symbolic and action-major layout semantics; it validates
declared shapes, not scientific probability normalization.
"""

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, List, Optional

from gnn.parsers.line_grammar import (
    VARIABLE_NAME,
    parse_assignment_head,
    strip_line_comment,
)
from gnn.schemas.matrix_literal import (
    declared_shape_agrees,
    format_shape,
    numeric_declared_shape,
    parse_matrix_literal,
)
from gnn.utils.runtime_safety.matrix_file import (
    load_matrix_file,
    parse_matrix_file_reference,
)

from .types import GNNParseError, GNNVariable

logger = logging.getLogger(__name__)

# Symbolic parameterizations name a matrix, a generator, or a constructed
# value instead of spelling out numbers: ``A``, ``Identity[30]``,
# ``identity(3)``. Literal-looking text (a leading ``{``, ``[``, ``(``, digit
# or sign) is still handed to the literal reader, so a malformed matrix stays
# a GNN-E002 error.
_SYMBOLIC_VALUE_RE = re.compile(rf"{VARIABLE_NAME}(?:\s*(?:\[.*\]|\(.*\)))?", re.DOTALL)


def _is_symbolic_parameterization(raw_value: str) -> bool:
    """Return whether a parameterization names a symbol rather than a literal."""
    return _SYMBOLIC_VALUE_RE.fullmatch(raw_value) is not None


def _parse_parameter_value(
    raw_value: str, declared_shape: Optional[Sequence[int]] = None
) -> Any:
    """Parse a numeric parameter value with the shared matrix-literal reader."""
    return parse_matrix_literal(raw_value, declared_shape)


def _parameter_shape(value: Any) -> tuple[list[int], bool]:
    """Return the nested sequence shape and whether any nested row is ragged."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if not value:
            return [0], False
        child_shapes: list[list[int]] = []
        ragged = False
        for child in value:
            child_shape, child_ragged = _parameter_shape(child)
            child_shapes.append(child_shape)
            ragged = ragged or child_ragged
        first_shape = child_shapes[0]
        if any(shape != first_shape for shape in child_shapes[1:]):
            ragged = True
        return [len(value), *first_shape], ragged
    return [], False


def _validate_parameter_assignment(
    *,
    variable_name: str,
    raw_value: str,
    end_line: int,
    var_map: dict[str, GNNVariable],
    file_path: Optional[str],
) -> list[GNNParseError]:
    """Validate one InitialParameterization assignment against declarations."""
    if variable_name not in var_map:
        return [
            GNNParseError(
                code="GNN-W003",
                message=f"Parameterization for undeclared variable '{variable_name}'",
                line=end_line,
                file=file_path,
                severity="warning",
            )
        ]

    decl = var_map[variable_name]
    expected_shape = numeric_declared_shape(decl.dimensions)
    if expected_shape is None:
        logger.debug(
            "Symbolic dimensions for '%s', skipping numeric check: %s",
            variable_name,
            decl.dimensions,
        )
        return []

    stripped_value = raw_value.strip()
    if _is_symbolic_parameterization(stripped_value):
        return [
            GNNParseError(
                code="GNN-W005",
                message=(
                    f"Parameterization of '{variable_name}' is not a literal; "
                    "shape not checked"
                ),
                line=end_line,
                file=file_path,
                severity="warning",
            )
        ]

    try:
        reference = parse_matrix_file_reference(stripped_value)
        if reference is not None:
            if file_path is None:
                return [
                    GNNParseError(
                        code="GNN-W005",
                        message=(
                            f"Parameterization of '{variable_name}' is in "
                            f"{reference.path!r}; its folder is unknown, so its "
                            "shape was not checked"
                        ),
                        line=end_line,
                        severity="warning",
                    )
                ]
            table = load_matrix_file(reference, Path(file_path).parent)
            if declared_shape_agrees(table.shape, expected_shape):
                return []
            return [
                GNNParseError(
                    code="GNN-E002",
                    message=(
                        f"Matrix '{variable_name}': declared shape "
                        f"{format_shape(expected_shape)} but {reference.path!r} has "
                        f"shape {format_shape(table.shape)}"
                    ),
                    line=end_line,
                    file=file_path,
                )
            ]
        parsed_value = _parse_parameter_value(raw_value, expected_shape)
    except (SyntaxError, ValueError, TypeError) as e:
        # A declared numeric variable whose literal cannot be read has no
        # checkable shape: report it instead of skipping the check.
        return [
            GNNParseError(
                code="GNN-E002",
                message=(
                    f"Matrix '{variable_name}': declared shape "
                    f"{format_shape(expected_shape)} but the parameterization "
                    f"could not be parsed: {e}"
                ),
                line=end_line,
                file=file_path,
            )
        ]

    actual_shape, ragged = _parameter_shape(parsed_value)
    if not ragged and declared_shape_agrees(actual_shape, expected_shape):
        return []

    ragged_suffix = " (ragged)" if ragged else ""
    return [
        GNNParseError(
            code="GNN-E002",
            message=(
                f"Matrix '{variable_name}': declared shape "
                f"{format_shape(expected_shape)} but parameterization has shape "
                f"{format_shape(actual_shape)}{ragged_suffix}"
            ),
            line=end_line,
            file=file_path,
        )
    ]


def validate_matrix_dimensions(
    content: str,
    variables: List[GNNVariable],
    *,
    file_path: Optional[str] = None,
) -> List[GNNParseError]:
    """
    Cross-validate InitialParameterization dimensions against StateSpaceBlock
    declarations.

    Returns list of GNNParseError for any mismatches.
    """
    errors: List[GNNParseError] = []
    var_map = {v.name: v for v in variables}

    in_param = False
    current_var: Optional[str] = None
    brace_depth = 0
    value_lines: list[str] = []

    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()

        if line.startswith("## "):
            if current_var is not None:
                errors.extend(
                    _validate_parameter_assignment(
                        variable_name=current_var,
                        raw_value="\n".join(value_lines),
                        end_line=line_no - 1,
                        var_map=var_map,
                        file_path=file_path,
                    )
                )
                current_var = None
                value_lines = []
                brace_depth = 0
            section_name = line[3:].strip()
            in_param = section_name == "InitialParameterization"
            continue

        if not in_param:
            continue
        if not line or line.startswith("#"):
            continue

        value_line = strip_line_comment(line)
        if not value_line:
            continue

        if (
            current_var is not None
            and not any(value_lines)
            and parse_assignment_head(value_line) is not None
        ):
            # ``A=`` with nothing after it before the next assignment.
            errors.extend(
                _validate_parameter_assignment(
                    variable_name=current_var,
                    raw_value="",
                    end_line=line_no - 1,
                    var_map=var_map,
                    file_path=file_path,
                )
            )
            current_var = None
            value_lines = []
            brace_depth = 0

        if current_var is not None:
            value_lines.append(value_line)
            brace_depth += value_line.count("{") - value_line.count("}")
        else:
            assign_head = parse_assignment_head(value_line)
            if assign_head is None:
                continue
            current_var, assignment_value = assign_head
            assignment_value = assignment_value.strip()
            value_lines = [assignment_value]
            brace_depth = assignment_value.count("{") - assignment_value.count("}")

        # ``A=`` with the literal on the following lines: keep collecting
        # until a value arrives and its braces balance.
        if current_var is not None and brace_depth <= 0 and any(value_lines):
            errors.extend(
                _validate_parameter_assignment(
                    variable_name=current_var,
                    raw_value="\n".join(value_lines),
                    end_line=line_no,
                    var_map=var_map,
                    file_path=file_path,
                )
            )
            current_var = None
            value_lines = []
            brace_depth = 0

    if current_var is not None:
        errors.extend(
            _validate_parameter_assignment(
                variable_name=current_var,
                raw_value="\n".join(value_lines),
                end_line=len(content.splitlines()),
                var_map=var_map,
                file_path=file_path,
            )
        )

    return errors
