"""GNN Z-notation serializer.

Serializes GNN internal representations to Z-notation format.

The specification is a round-trip carrier: the model schema declares each
variable as a function over its declared index ranges (``A: (1 .. 2) × (1 ..
3) → ℝ``); a symbolic size is a schema component and the array's domain is
stated in the predicate part. The state schema includes the model schema and
the operation schema changes it; no operation is specified. The model itself
travels in the ``MODEL_DATA`` comment.
"""

from typing import Any, List, cast

from .base_serializer import (
    BaseGNNSerializer,
    comment_lines,
    comment_safe_json,
    declared_shape,
    size_symbols,
)
from .common import GNNInternalRepresentation
from .identifiers import (
    IDENTIFIER_RULES,
    identifier_map,
    model_names,
    module_identifier,
)


class ZNotationSerializer(BaseGNNSerializer):
    """Serializer for Z notation formal specification language."""

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to Z notation format with embedded data."""
        lines: list[Any] = []

        # Z notation header
        rule = IDENTIFIER_RULES["z_notation"]
        model_name_clean = module_identifier(model.model_name, rule)
        schemas = [model_name_clean + suffix for suffix in ("", "State", "Operation")]
        sizes = size_symbols(model)
        names = identifier_map([*model_names(model), *sizes], rule, taken=schemas)
        lines.extend(
            comment_lines(f"Z Notation Specification for {model.model_name}", "% ")
        )
        lines.extend(comment_lines(model.annotation, "% "))
        lines.append("")

        # Model schema: sizes, then variables typed by their declared shape
        if model.variables:
            declarations = [f"│ {names[size]}: ℕ" for size in sizes]
            predicates: List[str] = []
            for var in sorted(model.variables, key=lambda v: v.name):
                declaration, predicate = self._shape_declaration(var, names)
                declarations.append(f"│ {declaration}")
                if predicate:
                    predicates.append(f"│ {predicate}")
            lines.append("┌─ " + model_name_clean + " ─┐")
            lines.extend(declarations)
            if predicates:
                lines.append("├─────────────────")
                lines.extend(predicates)
            lines.append("└─────────────────┘")
            lines.append("")

        # State schema includes the model schema
        lines.append("┌─ " + model_name_clean + "State ─┐")
        if model.variables:
            lines.append("│ " + model_name_clean)
        lines.append("└─────────────────┘")
        lines.append("")

        # Operation schema: a change of state, otherwise unspecified
        lines.append("┌─ " + model_name_clean + "Operation ─┐")
        lines.append("│ Δ" + model_name_clean + "State")
        lines.append("└─────────────────┘")
        lines.append("")

        # Embed complete model data as Z notation comment for round-trip fidelity
        model_data = self._create_embedded_model_data(model, names)

        # Add embedded JSON data as Z notation comment
        lines.append("% MODEL_DATA: " + comment_safe_json(model_data))
        lines.append("")

        return "\n".join(lines)

    def _shape_declaration(self, var: Any, names: dict[str, str]) -> tuple[str, str]:
        """Return a variable's declaration and, for symbolic sizes, its domain.

        Concrete sizes type the variable as a total function over its index
        ranges. A symbolic size is a component of the same schema, which a
        declaration cannot refer to, so the variable is a partial function
        from integer tuples and the predicate part fixes its domain.
        """
        name = names[var.name]
        element = self._map_to_z_type(var.data_type.value)
        axes = declared_shape(var)
        if not axes:
            return f"{name}: {element}", ""
        ranges = " × ".join(
            f"(1 .. {names.get(axis, axis) if isinstance(axis, str) else axis})"
            for axis in axes
        )
        if not any(isinstance(axis, str) for axis in axes):
            return f"{name}: {ranges} → {element}", ""
        indices = " × ".join("ℤ" for _ in axes)
        return f"{name}: {indices} ⇸ {element}", f"dom {name} = {ranges}"

    def _map_to_z_type(self, data_type: str) -> str:
        """Map GNN data types to Z notation types."""
        mapping: dict[str, Any] = {
            "categorical": "ℕ",
            "continuous": "ℝ",
            "binary": "𝔹",
            "integer": "ℤ",
            "float": "ℝ",
            "complex": "ℂ",
        }
        return cast("str", mapping.get(data_type, "ℕ"))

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
