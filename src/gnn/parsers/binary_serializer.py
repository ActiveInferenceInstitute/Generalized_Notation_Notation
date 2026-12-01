"""GNN binary serializer.

Serializes GNN internal representations to binary format.
"""

import base64
import pickle  # nosec B403
from typing import Any

from .base_serializer import BaseGNNSerializer
from .common import GNNInternalRepresentation


class BinarySerializer(BaseGNNSerializer):
    """Serializer for binary formats (Pickle) with enhanced round-trip support."""

    def serialize(self, model: GNNInternalRepresentation) -> str:
        """Convert GNN model to pickle format with embedded JSON data for round-trip."""
        # Create a comprehensive data structure for pickling
        # Complete model data for perfect round-trip
        complete_model_data: dict[str, Any] = {
            **self._create_embedded_model_data(model),
            "created_at": model.created_at.isoformat(),
            "modified_at": model.modified_at.isoformat(),
        }

        # Pickle the complete data structure
        pickled_data = pickle.dumps(complete_model_data)

        # Return as base64 encoded string for text representation
        return base64.b64encode(pickled_data).decode("ascii")

    def serialize_to_file(
        self, model: GNNInternalRepresentation, file_path: str
    ) -> None:
        """Serialize directly to binary pickle file."""
        complete_model_data: dict[str, Any] = {
            **self._create_embedded_model_data(model),
            "created_at": model.created_at.isoformat(),
            "modified_at": model.modified_at.isoformat(),
        }

        with open(file_path, "wb") as f:
            pickle.dump(complete_model_data, f)

    def serialize_pickle_direct(
        self, model: GNNInternalRepresentation, file_path: str
    ) -> None:
        """Direct binary pickle serialization."""
        self.serialize_to_file(model, file_path)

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
