"""XML Schema Definition (XSD) parser for GNN models."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union, cast

try:
    import defusedxml.ElementTree as ET
except ImportError as _exc:  # pragma: no cover - broken environment only
    raise RuntimeError(
        "defusedxml is a required dependency of gnn.parsers.schema_parser but "
        "could not be imported; the environment is broken. Reinstall with "
        "'uv sync' (see pyproject.toml)."
    ) from _exc

from ..common import (
    BaseGNNParser,
    Connection,
    ConnectionType,
    DataType,
    GNNInternalRepresentation,
    OntologyMapping,
    Parameter,
    ParseResult,
    TimeSpecification,
    Variable,
    VariableType,
    extract_embedded_json_data,
)
from ..identifiers import restore_identifiers
from .common import _time_specification_from_mapping


class XSDParser(BaseGNNParser):
    """Parser for XML Schema Definition (XSD) files."""

    def __init__(self) -> None:
        """Initialize the instance."""
        super().__init__()

    def _extract_embedded_json_data(self, content: str) -> Optional[Dict[str, Any]]:
        """Extract embedded JSON model data from schema comments."""
        return extract_embedded_json_data(
            content,
            [
                r"/\*\s*MODEL_DATA:\s*(\{.*?\})\s*\*/",  # /* MODEL_DATA: {...} */
                r"<!--\s*MODEL_DATA:\s*(\{.*?\})\s*-->",  # <!-- MODEL_DATA: {...} -->
                r"#\s*MODEL_DATA:\s*(\{.*?\})",  # # MODEL_DATA: {...}
                r"//\s*MODEL_DATA:\s*(\{.*?\})",  # // MODEL_DATA: {...}
            ],
        )

    def _parse_from_embedded_data(
        self, data: Dict[str, Any], result: ParseResult
    ) -> ParseResult:
        """Parse model from embedded JSON data for perfect round-trip."""
        try:
            # Restore original model data
            result.model.model_name = data.get("model_name", "SchemaModel")
            result.model.annotation = data.get("annotation", "")
            self._restore_embedded_extensions(result.model, data)
            result.model.version = data.get("version", "1.0")

            # Restore variables
            for var_data in data.get("variables", []):
                variable = Variable(
                    name=var_data["name"],
                    var_type=self._parse_enum_value(
                        VariableType, var_data.get("var_type", "hidden_state")
                    ),
                    data_type=self._parse_enum_value(
                        DataType, var_data.get("data_type", "categorical")
                    ),
                    dimensions=var_data.get("dimensions", [1]),
                    description=var_data.get("description", ""),
                    constraints=var_data.get("constraints") or {},
                )
                result.model.variables.append(variable)

            # Restore connections
            for conn_data in data.get("connections", []):
                connection = Connection(
                    annotation=conn_data.get("annotation"),
                    source_variables=conn_data.get("source_variables", []),
                    target_variables=conn_data.get("target_variables", []),
                    connection_type=self._parse_enum_value(
                        ConnectionType, conn_data.get("connection_type", "directed")
                    ),
                    description=conn_data.get("description", ""),
                    weight=conn_data.get("weight"),
                )
                result.model.connections.append(connection)

            result.model.parameters.extend(
                self._read_embedded_parameters(data, default_description="")
            )
            result.model.equations.extend(self._read_embedded_equations(data))

            # Restore other fields including time specification and ontology mappings
            if "time_specification" in data and data["time_specification"]:
                time_spec_data = data["time_specification"]
                if isinstance(time_spec_data, dict):
                    result.model.time_specification = _time_specification_from_mapping(
                        time_spec_data
                    )

            # Restore ontology mappings for XSD parser
            if "ontology_mappings" in data and data["ontology_mappings"]:
                ontology_data = data["ontology_mappings"]
                if isinstance(ontology_data, list):
                    result.model.ontology_mappings = [
                        OntologyMapping(
                            variable_name=str(mapping.get("variable_name", "")),
                            ontology_term=str(mapping.get("ontology_term", "")),
                            description=mapping.get("description"),
                        )
                        for mapping in ontology_data
                        if isinstance(mapping, dict)
                    ]

            # Keep the original annotation without modification for perfect round-trip

        except Exception as e:
            result.add_error(f"Failed to parse embedded data: {e}")

        restore_identifiers(result.model, data)
        return result

    def _parse_enum_value(self, enum_class: Any, value_str: str) -> Any:
        """Parse enum value from string."""
        try:
            # Try to get enum by value
            for enum_val in enum_class:
                if enum_val.value == value_str:
                    return enum_val
            # Recovery to first enum value
            return list(enum_class)[0]
        except (TypeError, AttributeError, ValueError, IndexError):
            return list(enum_class)[0]

    def get_supported_extensions(self) -> List[str]:
        """Return supported extensions."""
        return [".xsd"]

    def parse_file(self, file_path: str) -> ParseResult:
        """Parse file."""
        try:
            # Read the file content first to check for embedded data
            with open(file_path, encoding="utf-8") as f:
                content = f.read()
            return self.parse_string(content)
        except Exception as e:
            result = ParseResult(model=self.create_empty_model())
            result.add_error(f"Failed to parse XSD file: {e}")
            return result

    def parse_string(self, content: str) -> ParseResult:
        # First try to extract embedded JSON model data from original content
        """Parse string."""
        embedded_data = self._extract_embedded_json_data(content)
        if embedded_data:
            result = ParseResult(model=self.create_empty_model())
            return self._parse_from_embedded_data(embedded_data, result)

        try:
            root = ET.fromstring(content)  # nosec B314
            return self.parse_xml_element(root)
        except Exception as e:
            result = ParseResult(model=self.create_empty_model())
            result.add_error(f"Failed to parse XSD content: {e}")
            return result

    def parse_xml_element(self, root: Any) -> ParseResult:
        """Parse xml element."""
        result = ParseResult(model=self.create_empty_model())

        # Convert XML element back to string to look for embedded data
        content = ET.tostring(root, encoding="unicode")

        # First try to extract embedded JSON model data
        embedded_data = self._extract_embedded_json_data(content)
        if embedded_data:
            return self._parse_from_embedded_data(embedded_data, result)

        # Recovery to basic XSD parsing
        result.model.model_name = root.get("targetNamespace", "XSDModel").split("/")[-1]

        # Parse element definitions
        for elem in root.findall(".//{http://www.w3.org/2001/XMLSchema}element"):
            name = elem.get("name")
            type_attr = elem.get("type", "string")

            if name:
                variable = Variable(
                    name=name,
                    var_type=self._infer_variable_type(name),
                    dimensions=[1],
                    data_type=self._map_xsd_type(type_attr),
                    description=f"XSD element of type {type_attr}",
                )
                result.model.variables.append(variable)

        return result

    def _map_xsd_type(self, xsd_type: str) -> DataType:
        """Handle map xsd type for internal callers."""
        type_mapping: dict[str, Any] = {
            "string": DataType.CATEGORICAL,
            "int": DataType.INTEGER,
            "integer": DataType.INTEGER,
            "float": DataType.FLOAT,
            "double": DataType.FLOAT,
            "boolean": DataType.BINARY,
            "decimal": DataType.FLOAT,
        }
        return cast(
            "DataType", type_mapping.get(xsd_type.split(":")[-1], DataType.CATEGORICAL)
        )

    def _infer_variable_type(self, name: str) -> VariableType:
        """Handle infer variable type for internal callers."""
        name_lower = name.lower()
        if "state" in name_lower:
            return VariableType.HIDDEN_STATE
        elif "observation" in name_lower:
            return VariableType.OBSERVATION
        else:
            return VariableType.HIDDEN_STATE
