"""GNN Isabelle serializer.

Serializes GNN internal representations to Isabelle format.
"""

from typing import Any, cast

from .base_serializer import (
    BaseGNNSerializer,
    break_comment_tokens,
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


class IsabelleSerializer(BaseGNNSerializer):
    """Serializer for Isabelle/HOL format."""

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to Isabelle/HOL format."""
        lines: list[Any] = []

        # Theory header
        rule = IDENTIFIER_RULES["isabelle"]
        model_name_clean = module_identifier(model.model_name, rule)
        names, sizes = shape_identifiers(
            model,
            rule,
            taken=[model_name_clean, "dom", "gnn_value", "consts", "complex"],
        )
        lines.append(f"theory {model_name_clean}")
        lines.append("imports Complex_Main")
        lines.append("begin")
        lines.append("")

        # Documentation
        lines.append(self._text_block(model.model_name))
        if model.annotation:
            lines.append(self._text_block(model.annotation))
        lines.append("")

        # A partial map has exactly the requested shape when its domain
        # equals the product of the half-open index ranges.
        for size in sizes.values():
            lines.append(f'consts {size} :: "nat"')
        if model.variables:
            predicates = identifier_map(
                (f"{names[var.name]}_shape" for var in model.variables),
                rule,
                taken=[*names.values(), *sizes.values()],
            )
            for var in sorted(model.variables, key=lambda v: v.name):
                name = names[var.name]
                element = self._map_to_isabelle_type(var.data_type.value)
                axes = named_shape(var, sizes)
                if not axes:
                    lines.append(f'type_synonym {name} = "{element}"')
                    continue
                indices = " × ".join("nat" for _ in axes)
                if len(axes) > 1:
                    indices = f"({indices})"
                domain = " × ".join(f"{{..<{axis}}}" for axis in axes)
                lines.append(f'type_synonym {name} = "{indices} ⇀ {element}"')
                predicate = predicates[f"{name}_shape"]
                lines.append(f'definition {predicate} :: "{name} ⇒ bool" where')
                lines.append(f'  "{predicate} gnn_value ⟷ dom gnn_value = {domain}"')
            lines.append("")

        lines.append("end")

        # Embed complete model data as Isabelle comment for round-trip fidelity
        model_data = self._create_embedded_model_data(model, names)

        # Add embedded JSON data as Isabelle comment
        lines.append(
            "(* MODEL_DATA: "
            + comment_safe_json(model_data, escape_quotes=True)
            + " *)"
        )
        lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _text_block(text: str) -> str:
        """Return ``text`` as an Isabelle ``text`` cartouche.

        Cartouche delimiters inside ``text`` are broken (``\\<open>`` and
        ``\\<close>``) or written as ASCII angle brackets (``‹`` and ``›``),
        so the text cannot end its cartouche early; ``@{`` is broken so it
        cannot start an antiquotation.
        """
        body = break_comment_tokens(text, ("\\<open>", "\\<close>", "@{"))
        body = body.replace("‹", "<").replace("›", ">")
        return f"text \\<open>{body}\\<close>"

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

    def _map_to_isabelle_type(self, data_type: str) -> str:
        """Map GNN data types to Isabelle types."""
        mapping: dict[str, Any] = {
            "categorical": "nat",
            "continuous": "real",
            "binary": "bool",
            "integer": "int",
            "float": "real",
            "complex": "complex",
        }
        return cast("str", mapping.get(data_type, "string"))
