"""GNN Z-notation serializer.

Serializes GNN internal representations to Z-notation format.
"""

from typing import Any, cast

from .base_serializer import BaseGNNSerializer, comment_lines, comment_safe_json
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
        names = identifier_map(model_names(model), rule, taken=schemas)
        lines.extend(
            comment_lines(f"Z Notation Specification for {model.model_name}", "% ")
        )
        lines.extend(comment_lines(model.annotation, "% "))
        lines.append("")

        # Schema definitions for variables
        if model.variables:
            lines.append("┌─ " + model_name_clean + " ─┐")
            for var in sorted(model.variables, key=lambda v: v.name):
                z_type = self._map_to_z_type(var.data_type.value)
                lines.append(f"│ {names[var.name]}: {z_type}")
            lines.append("└─────────────────┘")
            lines.append("")

        # State schema
        lines.append("┌─ " + model_name_clean + "State ─┐")
        if model.variables:
            for var in sorted(model.variables, key=lambda v: v.name):
                lines.append(f"│ {names[var.name]}: ℕ")
            lines.append("│")
            lines.append("│ // State constraints")
            for var in model.variables:
                lines.append(f"│ {names[var.name]} ∈ ℕ")
        lines.append("└─────────────────┘")
        lines.append("")

        # Operations schema
        lines.append("┌─ " + model_name_clean + "Operation ─┐")
        lines.append("│ Δ" + model_name_clean + "State")
        lines.append("│")
        lines.append("│ // Operations preserve model invariants")
        lines.append("└─────────────────┘")
        lines.append("")

        # Embed complete model data as Z notation comment for round-trip fidelity
        model_data = self._create_embedded_model_data(model, names)

        # Add embedded JSON data as Z notation comment
        lines.append("% MODEL_DATA: " + comment_safe_json(model_data))
        lines.append("")

        return "\n".join(lines)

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
