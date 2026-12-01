"""GNN XSD serializer.

Serializes GNN internal representations to XSD format.
"""

from typing import Any, Dict, cast
from urllib.parse import quote
from xml.sax.saxutils import escape, quoteattr  # nosec B406 - writes, never parses

from .base_serializer import BaseGNNSerializer, comment_safe_json
from .common import GNNInternalRepresentation
from .identifiers import IDENTIFIER_RULES, identifier_map


class XSDSerializer(BaseGNNSerializer):
    """Serializer for XML Schema Definition format."""

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to XSD format."""
        lines: list[Any] = []

        # XML Schema header
        lines.append('<?xml version="1.0" encoding="UTF-8"?>')
        lines.append('<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"')
        namespace = quote(model.model_name.lower().replace(" ", "_"), safe="")
        lines.append(f'           targetNamespace="https://gnn/models/{namespace}"')
        lines.append('           elementFormDefault="qualified">')
        lines.append("")

        # Model documentation
        lines.append("  <xs:annotation>")
        lines.append("    <xs:documentation>")
        lines.append(f"      Generated GNN Schema for: {escape(model.model_name)}")
        lines.extend(
            f"      {line}".rstrip() for line in escape(model.annotation).splitlines()
        )
        lines.append("    </xs:documentation>")
        lines.append("  </xs:annotation>")
        lines.append("")

        # Root element
        lines.append('  <xs:element name="gnn_model">')
        lines.append("    <xs:complexType>")
        lines.append("      <xs:sequence>")

        # Variables: element names are XML NCNames.
        names = identifier_map(
            (var.name for var in model.variables), IDENTIFIER_RULES["xsd"]
        )
        if model.variables:
            lines.append('        <xs:element name="variables">')
            lines.append("          <xs:complexType>")
            lines.append("            <xs:sequence>")
            for var in sorted(model.variables, key=lambda v: v.name):
                xsd_type = self._map_to_xsd_type(var.data_type.value)
                lines.append(
                    f"              <xs:element name={quoteattr(names[var.name])}"
                    f' type="{xsd_type}"/>'
                )
            lines.append("            </xs:sequence>")
            lines.append("          </xs:complexType>")
            lines.append("        </xs:element>")

        lines.append("      </xs:sequence>")
        lines.append("    </xs:complexType>")
        lines.append("  </xs:element>")
        lines.append("")

        # Embed complete model data as XML comment for round-trip fidelity
        model_data = self._create_embedded_model_data(model, names)

        # Add embedded JSON data as XML comment
        lines.append("<!-- MODEL_DATA: " + comment_safe_json(model_data) + " -->")
        lines.append("")
        lines.append("</xs:schema>")

        return "\n".join(lines)

    def _serialize_time_spec(self, time_spec: Any) -> Dict[str, Any]:
        """Serialize TimeSpecification object to dict."""
        if not time_spec or not hasattr(time_spec, "__dict__"):
            return {}

        return {
            "time_type": getattr(time_spec, "time_type", "Static"),
            "discretization": getattr(time_spec, "discretization", None),
            "horizon": getattr(time_spec, "horizon", None),
            "step_size": getattr(time_spec, "step_size", None),
        }

    def _map_to_xsd_type(self, data_type: str) -> str:
        """Map GNN data types to XSD types."""
        mapping: dict[str, Any] = {
            "categorical": "xs:string",
            "continuous": "xs:double",
            "binary": "xs:boolean",
            "integer": "xs:int",
            "float": "xs:double",
            "complex": "xs:string",
        }
        return cast("str", mapping.get(data_type, "xs:string"))
