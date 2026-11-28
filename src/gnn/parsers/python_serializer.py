"""GNN Python serializer.

Serializes GNN internal representations to Python format.
"""

import json
from datetime import datetime
from typing import Any

from .base_serializer import BaseGNNSerializer
from .common import GNNInternalRepresentation


class PythonSerializer(BaseGNNSerializer):
    """Serializer for Python format."""

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to Python format."""
        lines: list[Any] = []

        # Header
        lines.append('"""')
        lines.append(f"GNN Model: {model.model_name}")
        lines.append(f"{model.annotation}")
        lines.append(f"Generated: {datetime.now().isoformat()}")
        lines.append('"""')
        lines.append("")
        lines.append("import numpy as np")
        lines.append("from typing import Dict, List, Any")
        lines.append("")

        # Model class
        model_name_clean = model.model_name.replace(" ", "").replace("-", "")
        lines.append(f"class {model_name_clean}Model:")
        lines.append(f'    """GNN Model: {model.model_name}"""')
        lines.append("")
        lines.append("    def __init__(self):")
        lines.append(f"        self.model_name = {json.dumps(model.model_name)}")
        lines.append(f"        self.version = {json.dumps(model.version)}")
        lines.append(f"        self.annotation = {json.dumps(model.annotation)}")
        lines.append("")

        # Variables
        if model.variables:
            lines.append("        # Variables")
            lines.append("        self.variables = {")
            for var in sorted(model.variables, key=lambda v: v.name):
                lines.append(f'            "{var.name}": {{')
                lines.append(f'                "type": "{var.var_type.value}",')
                lines.append(f'                "data_type": "{var.data_type.value}",')
                lines.append(f'                "dimensions": {var.dimensions},')
                if var.description:
                    lines.append(f'                "description": "{var.description}",')
                lines.append("            },")
            lines.append("        }")
            lines.append("")

        # Parameters
        if model.parameters:
            lines.append("        # Parameters")
            lines.append("        self.parameters = {")
            for param in sorted(model.parameters, key=lambda p: p.name):
                value_repr = (
                    repr(param.value)
                    if isinstance(param.value, str)
                    else str(param.value)
                )
                lines.append(f'            "{param.name}": {value_repr},')
            lines.append("        }")
            lines.append("")

        # Keep the legacy alias for readers of older Python model payloads.
        model_data = self._create_embedded_model_data(model)
        for parameter in model_data["parameters"]:
            parameter["param_type"] = parameter["type_hint"] or "constant"
        if model.time_specification is None:
            model_data["time_specification"] = None
        lines.append("# MODEL_DATA: " + json.dumps(model_data, separators=(",", ":")))
        lines.append("")

        return "\n".join(lines)
