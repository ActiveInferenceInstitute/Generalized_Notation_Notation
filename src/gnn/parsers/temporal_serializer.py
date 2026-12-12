"""GNN temporal serializer.

Serializes GNN internal representations to TLA+ and Agda.

The TLA+ module is a round-trip carrier: it declares each variable with a
type invariant over its declared shape (``s \\in [1..3 -> Real]``) and
symbolic sizes as ``CONSTANTS``, but has no ``Init`` or ``Next``; the model
itself travels in the ``MODEL_DATA`` comment.
"""

from typing import Any, Dict, List, cast

from .base_serializer import (
    BaseGNNSerializer,
    comment_safe_json,
    declared_shape,
    named_shape,
    shape_identifiers,
    size_symbols,
)
from .common import GNNInternalRepresentation
from .identifiers import IDENTIFIER_RULES, identifier_map, module_identifier


class TemporalSerializer(BaseGNNSerializer):
    """Serializer for temporal logic languages."""

    def __init__(self, target_format: str = "tla") -> None:
        """Initialize with target format (tla or agda)."""
        super().__init__()
        self.target_format = target_format

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to temporal logic format."""
        if self.target_format == "agda":
            return self._serialize_agda(model)
        else:
            return self._serialize_tla(model)

    def _serialize_tla(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to TLA+ format."""
        lines: list[Any] = []

        # Header
        rule = IDENTIFIER_RULES["tla_plus"]
        module = module_identifier(model.model_name, rule)
        sizes = size_symbols(model)
        names = identifier_map(
            [*(var.name for var in model.variables), *sizes], rule, taken=[module]
        )
        lines.append(f"---- MODULE {module} ----")
        lines.append("")
        lines.append("EXTENDS Naturals, Reals")
        lines.append("")

        # Symbolic axis sizes
        if sizes:
            lines.append("CONSTANTS")
            lines.append("  " + ", ".join(names[size] for size in sizes))
            lines.append("")

        # Variables
        if model.variables:
            lines.append("VARIABLES")
            var_names = [
                names[var.name] for var in sorted(model.variables, key=lambda v: v.name)
            ]
            lines.append("  " + ", ".join(var_names))
            lines.append("")

        # Type invariants
        if model.variables:
            lines.append("TypeOK ==")
            for var in sorted(model.variables, key=lambda v: v.name):
                tla_type = self._tla_shape_type(var, names)
                lines.append(f"  /\\ {names[var.name]} \\in {tla_type}")
            lines.append("")

        lines.append("====")

        # Embed complete model data as TLA+ comment for round-trip fidelity
        model_data = self._create_embedded_model_data(model, names)

        # Add embedded JSON data as TLA+ comment
        lines.append("\\* MODEL_DATA: " + comment_safe_json(model_data))
        lines.append("")

        return "\n".join(lines)

    def _serialize_time_spec(self, time_spec: Any) -> Any:
        """Serialize time specification object."""
        if not time_spec:
            return None
        return {
            "time_type": getattr(time_spec, "time_type", "dynamic"),
            "discretization": getattr(time_spec, "discretization", None),
            "horizon": getattr(time_spec, "horizon", None),
            "step_size": getattr(time_spec, "step_size", None),
        }

    def _serialize_ontology_mappings(self, mappings: Any) -> Any:
        """Serialize ontology mappings."""
        if not mappings:
            return []
        return [
            {
                "variable_name": mapping.variable_name
                if hasattr(mapping, "variable_name")
                else str(mapping),
                "ontology_term": mapping.ontology_term
                if hasattr(mapping, "ontology_term")
                else "",
                "description": getattr(mapping, "description", None),
            }
            for mapping in mappings
        ]

    def _map_to_tla_type(self, data_type: str) -> str:
        """Map a GNN data type to the TLA+ set of one element."""
        mapping: dict[str, Any] = {
            "categorical": "Nat",
            "continuous": "Real",
            "binary": "BOOLEAN",
            "integer": "Int",
            "float": "Real",
            "complex": "Real \\X Real",
        }
        return cast("str", mapping.get(data_type, "Real"))

    def _tla_shape_type(self, var: Any, names: Dict[str, str]) -> str:
        """Return the TLA+ set of a variable's values over its declared shape.

        A scalar is an element; an array is a function from the product of
        its index ranges, ``[(1..2) \\X (1..n) -> Real]``.
        """
        element = self._map_to_tla_type(var.data_type.value)
        axes = declared_shape(var)
        if not axes:
            return element
        ranges: List[str] = [
            f"1..{names.get(axis, axis) if isinstance(axis, str) else axis}"
            for axis in axes
        ]
        domain = (
            ranges[0] if len(ranges) == 1 else " \\X ".join(f"({r})" for r in ranges)
        )
        return f"[{domain} -> {element}]"

    def _serialize_agda(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to Agda format."""
        lines: list[Any] = []

        # Header
        rule = IDENTIFIER_RULES["agda"]
        module = module_identifier(model.model_name, rule)
        names, sizes = shape_identifiers(model, rule, taken=[module, "Fin"])
        lines.append(f"module {module} where")
        lines.append("")
        lines.append("open import Data.Bool using (Bool)")
        lines.append("open import Data.Nat using (ℕ)")
        lines.append("open import Data.Integer using (ℤ)")
        lines.append("open import Data.Fin using (Fin)")
        lines.append("open import Data.Product using (_×_)")
        lines.append("postulate")
        lines.append("  ℝ : Set")
        lines.append("")
        for size in sizes.values():
            lines.append(f"postulate {size} : ℕ")

        # Variable definitions
        if model.variables:
            lines.append("-- Variables")
            for var in sorted(model.variables, key=lambda v: v.name):
                element = self._map_to_agda_type(var.data_type.value)
                indices = [f"Fin {axis}" for axis in named_shape(var, sizes)]
                agda_type = " → ".join([*indices, element])
                lines.append(f"postulate {names[var.name]} : {agda_type}")
            lines.append("")

        # Embed complete model data as Agda comment for round-trip fidelity
        model_data = self._create_embedded_model_data(model, names)

        # Add embedded JSON data as Agda comment
        lines.append("{- MODEL_DATA: " + comment_safe_json(model_data) + " -}")
        lines.append("")

        return "\n".join(lines)

    def _map_to_agda_type(self, data_type: str) -> str:
        """Map GNN data types to Agda types."""
        mapping: dict[str, Any] = {
            "categorical": "ℕ",
            "continuous": "ℝ",
            "binary": "Bool",
            "integer": "ℤ",
            "float": "ℝ",
            "complex": "(ℝ × ℝ)",
        }
        return cast("str", mapping.get(data_type, "String"))


class TLASerializer(TemporalSerializer):
    """Specific serializer for TLA+ format."""

    def __init__(self) -> None:
        """Initialize the instance."""
        super().__init__(target_format="tla")


class AgdaSerializer(TemporalSerializer):
    """Specific serializer for Agda format."""

    def __init__(self) -> None:
        """Initialize the instance."""
        super().__init__(target_format="agda")
