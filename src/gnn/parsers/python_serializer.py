"""GNN Python serializer.

Serializes GNN internal representations to Python format.
"""

import re

from .base_serializer import BaseGNNSerializer, comment_safe_json
from .common import GNNInternalRepresentation


class PythonSerializer(BaseGNNSerializer):
    """Serializer for Python format."""

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to Python format."""
        lines: list[str] = []

        # Escape authored prose without moving the timestamp off its own line.
        title = f"GNN Model: {model.model_name}"
        header = "\n".join(
            line.encode("unicode_escape").decode("ascii").replace('"', r"\"")
            for line in f"{title}\n{model.annotation}".split("\n")
        )
        generated_at = self._generated_at()
        generated = [f"Generated: {generated_at}"] if generated_at else []
        lines.extend(['"""', header, *generated, '"""'])
        lines.append("")
        lines.append("import numpy as np")
        lines.append("from typing import Dict, List, Any")
        lines.append("")

        # Model class
        class_name = model.model_name.replace(" ", "").replace("-", "") + "Model"
        if not class_name.isidentifier():
            class_name = "_" + re.sub(r"\W", "_", class_name, flags=re.ASCII)
        lines.append(f"class {class_name}:")
        lines.append(f"    {title!r}")
        lines.append("")
        lines.append("    def __init__(self):")
        lines.append(f"        self.model_name = {model.model_name!r}")
        lines.append(f"        self.version = {model.version!r}")
        lines.append(f"        self.annotation = {model.annotation!r}")
        lines.append("")

        # Variables
        if model.variables:
            lines.append("        # Variables")
            lines.append("        self.variables = {")
            for var in sorted(model.variables, key=lambda v: v.name):
                lines.append(f"            {var.name!r}: {{")
                lines.append(f'                "type": "{var.var_type.value}",')
                lines.append(f'                "data_type": "{var.data_type.value}",')
                lines.append(f'                "dimensions": {var.dimensions},')
                if var.description:
                    lines.append(f'                "description": {var.description!r},')
                lines.append("            },")
            lines.append("        }")
            lines.append("")

        # Parameters
        if model.parameters:
            lines.append("        # Parameters")
            lines.append("        self.parameters = {")
            for param in sorted(model.parameters, key=lambda p: p.name):
                lines.append(f"            {param.name!r}: {param.value!r},")
            lines.append("        }")
            lines.append("")

        # Include the alias understood by existing Python payload readers.
        model_data = self._create_embedded_model_data(model)
        for parameter in model_data["parameters"]:
            parameter["param_type"] = parameter["type_hint"] or "constant"
        if model.time_specification is None:
            model_data["time_specification"] = None
        lines.append("# MODEL_DATA: " + comment_safe_json(model_data))
        lines.append("")

        return "\n".join(lines)
