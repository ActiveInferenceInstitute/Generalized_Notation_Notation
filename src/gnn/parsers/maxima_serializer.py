"""GNN Maxima serializer.

Serializes GNN internal representations to Maxima format.
"""

from typing import Any

from .base_serializer import BaseGNNSerializer, block_comment_text, comment_safe_json
from .common import GNNInternalRepresentation
from .identifiers import IDENTIFIER_RULES, identifier_map, model_names


class MaximaSerializer(BaseGNNSerializer):
    """Serializer for Maxima symbolic computation format with embedded data support."""

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to Maxima format with embedded data."""
        lines: list[Any] = []

        # Header
        lines.append(self._comment(f"GNN Model: {model.model_name}"))
        if model.annotation:
            lines.append(self._comment(model.annotation))
        lines.append("")

        # Variables and parameters share Maxima's namespace.
        names = identifier_map(
            model_names(model, parameters=True), IDENTIFIER_RULES["maxima"]
        )

        # Variables
        if model.variables:
            lines.append("/* Variables */")
            for var in sorted(model.variables, key=lambda v: v.name):
                if var.dimensions:
                    dims_str = f"[{','.join(map(str, var.dimensions))}]"
                    lines.append(f"{names[var.name]}: matrix{dims_str};")
                else:
                    lines.append(f"{names[var.name]}: 0;")
            lines.append("")

        # Parameters
        if model.parameters:
            lines.append("/* Parameters */")
            for param in sorted(model.parameters, key=lambda p: p.name):
                lines.append(f"{names[param.name]}: {param.value};")
            lines.append("")

        # Connections as function dependencies
        if model.connections:
            lines.append("/* Connections */")
            for _, conn in enumerate(model.connections):
                if hasattr(conn, "source_variables") and hasattr(
                    conn, "target_variables"
                ):
                    sources = conn.source_variables
                    targets = conn.target_variables
                    for target in targets:
                        for source in sources:
                            lines.append(f"/* {target} depends on {source} */")
            lines.append("")

        # Equations
        if model.equations:
            lines.append("/* Equations */")
            for eq in model.equations:
                if hasattr(eq, "content"):
                    lines.append(self._comment(eq.content))
            lines.append("")

        # Embed complete model data as Maxima comment for round-trip fidelity
        model_data = self._create_embedded_model_data(model, names)

        # Add embedded JSON data as Maxima comment
        lines.append("/* MODEL_DATA: " + comment_safe_json(model_data) + " */")
        lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _comment(text: str) -> str:
        """Return ``text`` as one Maxima comment (``/*`` and ``*/`` broken)."""
        return f"/* {block_comment_text(text, '/*', '*/')} */"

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
