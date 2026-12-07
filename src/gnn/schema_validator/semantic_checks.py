"""Semantic validation checks for :mod:`gnn.schema_validator.validator`.

Holds semantic consistency, Active Inference convention, and
mathematical-consistency checks mixed into GNNValidator.
"""

import logging
from typing import Any

from gnn.types import ParsedGNN, ValidationResult

logger = logging.getLogger(__name__)


class SemanticChecksMixin:
    """Mixin holding semantic consistency validation methods."""

    def _validate_semantics(self, parsed: ParsedGNN, result: ValidationResult) -> Any:
        """Validate semantic consistency of parsed GNN model."""
        # Validate variable references in connections
        variable_names = set(parsed.variables)

        for connection in parsed.connections:
            # Check source variables
            source_vars = (
                connection.source
                if isinstance(connection.source, list)
                else [connection.source]
            )
            for var in source_vars:
                if var not in variable_names and not self._is_valid_variable_reference(
                    var
                ):
                    result.errors.append(
                        f"Undefined variable in connection source: {var}"
                    )

            # Check target variables
            target_vars = (
                connection.target
                if isinstance(connection.target, list)
                else [connection.target]
            )
            for var in target_vars:
                if var not in variable_names and not self._is_valid_variable_reference(
                    var
                ):
                    result.errors.append(
                        f"Undefined variable in connection target: {var}"
                    )

        # Validate Active Inference conventions
        self._validate_active_inference_conventions(parsed, result)

        # Validate mathematical consistency
        self._validate_mathematical_consistency(parsed, result)

    def _is_valid_variable_reference(self, var: str) -> bool:
        """Check if variable reference follows GNN conventions."""
        # Handle complex variable references like (A,B) or time-indexed variables
        return (var.startswith("(") and var.endswith(")")) or "=" in var

    def _validate_active_inference_conventions(
        self, parsed: ParsedGNN, result: ValidationResult
    ) -> Any:
        """Validate Active Inference naming and structure conventions."""
        # Check for proper A, B, C, D matrix naming
        ai_matrices: dict[str, Any] = {"A": [], "B": [], "C": [], "D": []}

        for var_name, _var in parsed.variables.items():
            if var_name.startswith("A_m"):
                ai_matrices["A"].append(var_name)
            elif var_name.startswith("B_f"):
                ai_matrices["B"].append(var_name)
            elif var_name.startswith("C_m"):
                ai_matrices["C"].append(var_name)
            elif var_name.startswith("D_f"):
                ai_matrices["D"].append(var_name)

        # Validate matrix dimension consistency
        if ai_matrices["A"] and ai_matrices["D"]:
            result.metadata["active_inference_matrices"] = ai_matrices

        # Check for proper state/observation variable naming
        state_vars = [name for name in parsed.variables if name.startswith("s_f")]
        obs_vars = [name for name in parsed.variables if name.startswith("o_m")]

        if state_vars:
            result.metadata["state_variables"] = state_vars
        if obs_vars:
            result.metadata["observation_variables"] = obs_vars

    def _validate_mathematical_consistency(
        self, parsed: ParsedGNN, result: ValidationResult
    ) -> Any:
        """Validate mathematical consistency of parameters and dimensions."""
        # Check for matrix dimension consistency with variable definitions
        for param_name, param_value in parsed.parameters.items():
            if param_name in parsed.variables:
                var = parsed.variables[param_name]

                # Validate matrix dimensions match variable dimensions
                if (
                    isinstance(param_value, list)
                    and param_value
                    and isinstance(param_value[0], list)
                ):
                    # Matrix parameter
                    matrix_rows = len(param_value)
                    matrix_cols = len(param_value[0]) if param_value else 0

                    expected_dims = var.dimensions
                    if len(expected_dims) >= 2:
                        if (
                            matrix_rows != expected_dims[0]
                            or matrix_cols != expected_dims[1]
                        ):
                            result.warnings.append(
                                f"Matrix {param_name} dimensions {matrix_rows}x{matrix_cols} "
                                f"don't match variable definition {expected_dims}"
                            )

        self._check_probability_tensors(parsed, result)

    def _check_probability_tensors(
        self, parsed: ParsedGNN, result: ValidationResult
    ) -> None:
        """Warn about A/B/D tensors that are not normalized on their probability axis.

        Delegates to :func:`gnn.extract.pomdp_stochastic.stochastic_diagnostics`,
        the shared contract: ``A`` sums to 1 over its leading observation axis
        (columns), ``B`` over its next-state axis, ``D`` over its single axis.
        Tensors whose values were not parsed as numbers are skipped here; the
        dimension check above already reports them.
        """
        from gnn.extract.pomdp_state import POMDPStateSpace
        from gnn.extract.pomdp_stochastic import (
            PROBABILITY_CODE,
            stochastic_diagnostics,
        )

        tensors = {
            name: value
            for name, value in parsed.parameters.items()
            if name in parsed.variables
            and name[:1] in {"A", "B", "D"}
            and (len(name) == 1 or name[1] == "_")
            and isinstance(value, (list, tuple))
            and _all_numbers(value)
        }
        if not tensors:
            return
        space = POMDPStateSpace(
            num_states=0, num_observations=0, num_actions=0, matrices=tensors
        )
        for diagnostic in stochastic_diagnostics(space):
            if diagnostic.code == PROBABILITY_CODE:
                detail = diagnostic.message.removeprefix(f"{diagnostic.tensor}: ")
                result.warnings.append(
                    f"Matrix {diagnostic.tensor} may not be properly stochastic: "
                    f"{detail}"
                )


def _all_numbers(value: Any) -> bool:
    """True when every leaf of a nested list/tuple is a real (non-bool) number."""
    if isinstance(value, (list, tuple)):
        return bool(value) and all(_all_numbers(item) for item in value)
    return isinstance(value, (int, float)) and not isinstance(value, bool)
