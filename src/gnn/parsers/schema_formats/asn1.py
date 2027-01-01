"""ASN.1 schema parser for GNN models."""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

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
from .common import _extract_line_model_data, _time_specification_from_mapping


class ASN1Parser(BaseGNNParser):
    """Parser for ASN.1 schema definition files."""

    def __init__(self) -> None:
        """Initialize the instance."""
        super().__init__()
        self.module_pattern = re.compile(
            r"(\w+)\s+DEFINITIONS.*::=\s*BEGIN", re.IGNORECASE
        )
        self.sequence_pattern = re.compile(
            r"(\w+)\s*::=\s*SEQUENCE\s*\{([^}]+)\}", re.IGNORECASE | re.DOTALL
        )
        self.field_pattern = re.compile(
            r"(\w+)\s+([A-Z][A-Z0-9]*(?:\s+[A-Z0-9]*)*)", re.IGNORECASE
        )

    def _extract_embedded_json_data(self, content: str) -> Optional[Dict[str, Any]]:
        """Extract embedded JSON model data from schema comments."""
        block_data = extract_embedded_json_data(
            content,
            [
                r"/\*\s*MODEL_DATA:\s*(\{.*?\})\s*\*/",  # /* MODEL_DATA: {...} */
                r"<!--\s*MODEL_DATA:\s*(\{.*?\})\s*-->",  # <!-- MODEL_DATA: {...} -->
                r"#\s*MODEL_DATA:\s*(\{.*?\})",  # # MODEL_DATA: {...}
                r"//\s*MODEL_DATA:\s*(\{.*?\})",  # // MODEL_DATA: {...}
            ],
        )
        if block_data is not None:
            return block_data
        return _extract_line_model_data(content, "--")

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

            # Restore time specification for ASN1 parser
            if "time_specification" in data and data["time_specification"]:
                time_spec_data = data["time_specification"]
                if isinstance(time_spec_data, dict):
                    result.model.time_specification = _time_specification_from_mapping(
                        time_spec_data
                    )

            # Restore ontology mappings for ASN1 parser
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
        return [".asn1", ".asn"]

    def parse_file(self, file_path: str) -> ParseResult:
        """Parse file."""
        try:
            with open(file_path, encoding="utf-8") as f:
                content = f.read()
            return self.parse_string(content)
        except Exception as e:
            result = ParseResult(model=self.create_empty_model())
            result.add_error(f"Failed to read ASN.1 file: {e}")
            return result

    def parse_string(self, content: str) -> ParseResult:
        """Parse string."""
        result = ParseResult(model=self.create_empty_model())

        try:
            # First try to extract embedded JSON model data
            embedded_data = self._extract_embedded_json_data(content)
            if embedded_data:
                return self._parse_from_embedded_data(embedded_data, result)

            # Extract module name
            module_match = self.module_pattern.search(content)
            if module_match:
                result.model.model_name = f"{module_match.group(1)}Model"
            else:
                result.model.model_name = "ASN1Model"

            # Parse SEQUENCE definitions
            for match in self.sequence_pattern.finditer(content):
                seq_name = match.group(1)
                seq_body = match.group(2)

                # Parse fields within the sequence
                for field_match in self.field_pattern.finditer(seq_body):
                    field_name = field_match.group(1)
                    field_type = field_match.group(2).strip()

                    variable = Variable(
                        name=field_name,
                        var_type=self._infer_variable_type(field_name),
                        dimensions=self._parse_asn1_dimensions(field_type),
                        data_type=self._map_asn1_type(field_type),
                        description=f"ASN.1 {seq_name} field of type {field_type}",
                    )
                    result.model.variables.append(variable)

            result.model.annotation = "Parsed from ASN.1 schema definition"

        except Exception as e:
            result.add_error(f"ASN.1 parsing error: {e}")

        return result

    def _parse_asn1_dimensions(self, type_def: str) -> List[int]:
        """Parse asn1 dimensions."""
        if "SEQUENCE OF" in type_def.upper():
            return [1]  # Array/list type
        elif "CHOICE" in type_def.upper():
            return [1]  # Union type
        return []

    def _map_asn1_type(self, type_def: str) -> DataType:
        """Handle map asn1 type for internal callers."""
        type_upper = type_def.upper()
        if "INTEGER" in type_upper:
            return DataType.INTEGER
        elif "REAL" in type_upper:
            return DataType.FLOAT
        elif "BOOLEAN" in type_upper:
            return DataType.BINARY
        elif "UTF8STRING" in type_upper or "OCTET STRING" in type_upper:
            return DataType.CATEGORICAL
        elif "SEQUENCE" in type_upper:
            return DataType.CATEGORICAL
        return DataType.CATEGORICAL

    def _infer_variable_type(self, name: str) -> VariableType:
        """Handle infer variable type for internal callers."""
        name_lower = name.lower()
        if "state" in name_lower or "hidden" in name_lower:
            return VariableType.HIDDEN_STATE
        elif "observation" in name_lower or "obs" in name_lower:
            return VariableType.OBSERVATION
        elif "action" in name_lower or "control" in name_lower:
            return VariableType.ACTION
        else:
            return VariableType.HIDDEN_STATE
