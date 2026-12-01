"""GNN Scala serializer.

Serializes GNN internal representations to Scala format.
"""

from typing import Any

from .base_serializer import BaseGNNSerializer, comment_safe_json
from .common import GNNInternalRepresentation
from .identifiers import (
    IDENTIFIER_RULES,
    identifier_map,
    model_names,
    module_identifier,
)


class ScalaSerializer(BaseGNNSerializer):
    """Serializer for Scala categorical specifications."""

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to Scala categorical format."""
        lines: list[Any] = []

        # Package and imports
        lines.append("package gnn.categorical")
        lines.append("")
        lines.append("import cats._")
        lines.append("import cats.implicits._")
        lines.append("import cats.arrow.Category")
        lines.append("")

        # Model object
        rule = IDENTIFIER_RULES["scala"]
        object_name = module_identifier(model.model_name, rule, suffix="Model")
        names = identifier_map(model_names(model), rule, taken=[object_name])
        lines.append(f"object {object_name} {{")
        lines.append("")

        # State space definition
        if model.variables:
            lines.append("  // State Space")
            for var in sorted(model.variables, key=lambda v: v.name):
                var_type = self._map_variable_type(var)
                lines.append(f"  type {names[var.name]} = {var_type}")
            lines.append("")

        # Morphisms (connections)
        if model.connections:
            lines.append("  // Morphisms")
            sorted_conns = sorted(
                model.connections,
                key=lambda c: (
                    ",".join(sorted(c.source_variables)),
                    ",".join(sorted(c.target_variables)),
                ),
            )
            morphisms = dict.fromkeys(
                (names[src], names[tgt])
                for conn in sorted_conns
                for src in sorted(conn.source_variables)
                for tgt in sorted(conn.target_variables)
            )
            for src, tgt in morphisms:
                lines.append(f"  val {src}To{tgt}: {src} => {tgt} = identity")
            lines.append("")

        lines.append("}")

        # Embed complete model data as Scala comment for round-trip fidelity
        model_data = self._create_embedded_model_data(model, names)

        # Add embedded JSON data as Scala comment
        lines.append("// MODEL_DATA: " + comment_safe_json(model_data))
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

    def _map_variable_type(self, var: Any) -> str:
        """Map GNN variable types to Scala types."""
        if var.data_type.value == "categorical":
            return "List[Double]"
        elif var.data_type.value == "continuous":
            return "Double"
        elif var.data_type.value == "binary":
            return "Boolean"
        else:
            return "Any"
