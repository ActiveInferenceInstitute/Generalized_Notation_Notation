"""
Schemas module for GNN

This module contains schema definitions in various formats (JSON, YAML, Protocol Buffers, etc.).
The package root exposes no Python API. Beside the schema files it holds two
standard-library leaves: ``section_contract`` (the section universe) and
``extension_registry`` (registered extension sections and the private
``X-<Owner>-<Name>`` naming rule).
"""

__all__: list[str] = []

# Module contents are imported by concrete schema modules as needed.
