"""GNN functional serializer.

Serializes GNN internal representations to functional format.
"""

from typing import Any, cast

from .base_serializer import (
    BaseGNNSerializer,
    comment_safe_json,
    named_shape,
    shape_identifiers,
)
from .common import GNNInternalRepresentation
from .identifiers import (
    IDENTIFIER_RULES,
    identifier_map,
    module_identifier,
)


class FunctionalSerializer(BaseGNNSerializer):
    """Serializer for functional programming languages."""

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to Haskell format."""
        lines: list[Any] = []

        # Module declaration
        # Types and constructors start uppercase; functions start lowercase.
        model_name_clean = module_identifier(
            model.model_name, IDENTIFIER_RULES["haskell"]
        )
        names, sizes = shape_identifiers(
            model, IDENTIFIER_RULES["haskell"], taken=["Finite", "Natural", "Nat"]
        )
        lines.append("{-# LANGUAGE DataKinds, TypeFamilies #-}")
        lines.append(f"module {model_name_clean} where")
        lines.append("")
        lines.append("import Data.Finite (Finite)")
        lines.append("import GHC.TypeLits (Nat)")
        lines.append("import Numeric.Natural (Natural)")
        lines.append("")
        for size in sizes.values():
            lines.append(f"type family {size} :: Nat")

        # Data types for variables
        if model.variables:
            lines.append("-- Variable Types")
            for var in sorted(model.variables, key=lambda v: v.name):
                element = self._map_to_haskell_type(var.data_type.value)
                indices = [f"Finite {axis}" for axis in named_shape(var, sizes)]
                haskell_type = (
                    "(" + " -> ".join([*indices, element]) + ")" if indices else element
                )
                type_name = names[var.name]
                lines.append(f"data {type_name} = {type_name} {haskell_type}")
            lines.append("")

        # Connections as functions
        if model.connections:
            lines.append("-- Connections as Functions")
            pairs = dict.fromkeys(
                (names[source], names[target])
                for conn in model.connections
                for source in conn.source_variables
                for target in conn.target_variables
            )
            functions = identifier_map(
                (
                    source[0].lower() + source[1:] + "To" + target
                    for source, target in pairs
                ),
                IDENTIFIER_RULES["haskell_function"],
            )
            for source, target in pairs:
                function = functions[source[0].lower() + source[1:] + "To" + target]
                lines.append(f"-- {function} :: {source} -> {target}")
            lines.append("")

        # Embed complete model data as Haskell comment for round-trip fidelity
        model_data = self._create_embedded_model_data(model, names)

        # Add embedded JSON data as Haskell comment
        lines.append("-- MODEL_DATA: " + comment_safe_json(model_data))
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

    def _map_to_haskell_type(self, data_type: str) -> str:
        """Map GNN data types to Haskell types."""
        mapping: dict[str, Any] = {
            "categorical": "Natural",
            "continuous": "Double",
            "binary": "Bool",
            "integer": "Int",
            "float": "Double",
            "complex": "(Double, Double)",
        }
        return cast("str", mapping.get(data_type, "String"))
