"""Z Notation specification parser for GNN models."""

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
from .common import _extract_line_model_data


class ZNotationParser(BaseGNNParser):
    """Parser for Z notation formal specification files with embedded data support."""

    def __init__(self) -> None:
        """Initialize the instance."""
        super().__init__()
        self.schema_pattern = re.compile(r"┌─\s*(\w+)\s*─+┐\s*([^└]+)└─+┘", re.DOTALL)
        self.declaration_pattern = re.compile(r"(\w+)\s*:\s*([^\n]+)", re.MULTILINE)

    def get_supported_extensions(self) -> List[str]:
        """Return supported extensions."""
        return [".zed", ".z"]

    def _extract_embedded_json_data(self, content: str) -> Optional[Dict[str, Any]]:
        """Extract embedded JSON model data from Z notation comments."""
        return _extract_line_model_data(content, "%")

    def _parse_from_embedded_data(
        self, embedded_data: Dict[str, Any], result: ParseResult
    ) -> ParseResult:
        """Parse model from embedded JSON data for perfect round-trip fidelity."""
        try:
            result.model.model_name = embedded_data.get("model_name", "ZNotationModel")
            result.model.annotation = embedded_data.get("annotation", "")
            result.model.version = embedded_data.get("version", result.model.version)
            self._restore_embedded_extensions(result.model, embedded_data)

            # Restore variables
            for var_data in embedded_data.get("variables", []):
                var = Variable(
                    name=var_data["name"],
                    var_type=VariableType(var_data.get("var_type", "hidden_state")),
                    data_type=DataType(var_data.get("data_type", "categorical")),
                    dimensions=var_data.get("dimensions", []),
                    description=var_data.get("description"),
                    constraints=var_data.get("constraints") or {},
                )
                result.model.variables.append(var)

            # Restore connections
            for conn_data in embedded_data.get("connections", []):
                conn = Connection(
                    annotation=conn_data.get("annotation"),
                    description=conn_data.get("description"),
                    weight=conn_data.get("weight"),
                    source_variables=conn_data.get("source_variables", []),
                    target_variables=conn_data.get("target_variables", []),
                    connection_type=ConnectionType(
                        conn_data.get("connection_type", "directed")
                    ),
                )
                result.model.connections.append(conn)

            result.model.parameters.extend(
                self._read_embedded_parameters(embedded_data)
            )
            result.model.equations.extend(self._read_embedded_equations(embedded_data))

            # Restore time specification
            if embedded_data.get("time_specification"):
                from .common import TimeSpecification

                time_data = embedded_data["time_specification"]
                result.model.time_specification = TimeSpecification(
                    time_type=time_data.get("time_type", "dynamic"),
                    discretization=time_data.get("discretization"),
                    horizon=time_data.get("horizon"),
                    step_size=time_data.get("step_size"),
                    metadata=time_data.get("metadata", {}),
                )

            # Restore ontology mappings
            for mapping_data in embedded_data.get("ontology_mappings", []):
                from ..common import OntologyMapping

                mapping = OntologyMapping(
                    variable_name=mapping_data.get("variable_name", ""),
                    ontology_term=mapping_data.get("ontology_term", ""),
                    description=mapping_data.get("description"),
                )
                result.model.ontology_mappings.append(mapping)

            restore_identifiers(result.model, embedded_data)
            return result

        except Exception as e:
            result.add_error(f"Failed to parse embedded data: {e}")
            return result

    def parse_file(self, file_path: str) -> ParseResult:
        """Parse file."""
        try:
            with open(file_path, encoding="utf-8") as f:
                content = f.read()
            return self.parse_string(content)
        except Exception as e:
            result = ParseResult(model=self.create_empty_model())
            result.add_error(f"Failed to read Z notation file: {e}")
            return result

    def parse_string(self, content: str) -> ParseResult:
        """Parse string."""
        result = ParseResult(model=self.create_empty_model())

        try:
            # A present invalid payload is a failed interchange, not a native
            # declaration with a different identity.
            embedded_data = self._extract_embedded_json_data(content)
            if embedded_data:
                return self._parse_from_embedded_data(embedded_data, result)

            result.model.model_name = "ZNotationModel"
            # Parse schema definitions
            for schema_match in self.schema_pattern.finditer(content):
                schema_name = schema_match.group(1)
                schema_body = schema_match.group(2)

                # Parse declarations within the schema
                for decl_match in self.declaration_pattern.finditer(schema_body):
                    var_name = decl_match.group(1)
                    var_type = decl_match.group(2).strip()

                    variable = Variable(
                        name=var_name,
                        var_type=self._infer_variable_type(var_name),
                        dimensions=[1],
                        data_type=self._map_z_type(var_type),
                        description=f"Z notation schema {schema_name} variable : {var_type}",
                    )
                    result.model.variables.append(variable)

            result.model.annotation = "Parsed from Z notation formal specification"

        except Exception as e:
            result.add_error(f"Z notation parsing error: {e}")

        return result

    def _map_z_type(self, z_type: str) -> DataType:
        """Handle map z type for internal callers."""
        if "ℕ" in z_type or "NAT" in z_type:
            return DataType.INTEGER
        elif "ℝ" in z_type or "REAL" in z_type:
            return DataType.FLOAT
        elif "𝔹" in z_type or "BOOL" in z_type:
            return DataType.BINARY
        else:
            return DataType.CATEGORICAL

    def _infer_variable_type(self, name: str) -> VariableType:
        """Handle infer variable type for internal callers."""
        name_lower = name.lower()
        if "state" in name_lower:
            return VariableType.HIDDEN_STATE
        elif "observation" in name_lower:
            return VariableType.OBSERVATION
        else:
            return VariableType.HIDDEN_STATE
