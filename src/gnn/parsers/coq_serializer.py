"""GNN Coq serializer.

Serializes GNN internal representations to Coq format.
"""

from typing import Any, cast

from .base_serializer import BaseGNNSerializer, block_comment_text, comment_safe_json
from .common import GNNInternalRepresentation
from .identifiers import (
    IDENTIFIER_RULES,
    identifier_map,
    model_names,
    module_identifier,
)


def coq_comment(text: str) -> str:
    """Return ``text`` as one Coq comment.

    Coq comments nest and read string literals, so ``(*`` and ``*)`` are
    broken and every quote is doubled: an unpaired quote would open a string
    that runs past the comment's end.
    """
    body = block_comment_text(text, "(*", "*)").replace('"', '""')
    return f"(* {body} *)"


class CoqSerializer(BaseGNNSerializer):
    """Serializer for Coq format."""

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to Coq format."""
        lines: list[Any] = []

        # Header
        lines.append(coq_comment(f"GNN Model: {model.model_name}"))
        if model.annotation:
            lines.append(coq_comment(model.annotation))
        lines.append("")
        lines.append("Require Import Reals.")
        lines.append("Require Import List.")
        lines.append("")

        # Module
        rule = IDENTIFIER_RULES["coq"]
        model_name_clean = module_identifier(model.model_name, rule)
        names = identifier_map(model_names(model), rule, taken=[model_name_clean])
        lines.append(f"Module {model_name_clean}.")
        lines.append("")

        # Variable declarations
        if model.variables:
            lines.append("(* Variables *)")
            for var in sorted(model.variables, key=lambda v: v.name):
                coq_type = self._map_to_coq_type(var.data_type.value)
                lines.append(f"Parameter {names[var.name]} : {coq_type}.")
            lines.append("")

        lines.append(f"End {model_name_clean}.")

        # Embed complete model data as Coq comment for round-trip fidelity
        model_data = self._create_embedded_model_data(model, names)

        # Add embedded JSON data as Coq comment
        lines.append(
            "(* MODEL_DATA: "
            + comment_safe_json(model_data, escape_quotes=True)
            + " *)"
        )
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

    def _map_to_coq_type(self, data_type: str) -> str:
        """Map GNN data types to Coq types."""
        mapping: dict[str, Any] = {
            "categorical": "list nat",
            "continuous": "R",
            "binary": "bool",
            "integer": "Z",
            "float": "R",
            "complex": "string",
        }
        return cast("str", mapping.get(data_type, "string"))
