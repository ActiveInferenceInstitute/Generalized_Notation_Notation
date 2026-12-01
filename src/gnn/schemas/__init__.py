"""
Schemas module for GNN

This module contains schema definitions in various formats (JSON, YAML, Protocol Buffers, etc.).
The package root exposes no Python API. Beside the schema files it holds three
standard-library leaves imported by path: ``section_contract`` (the section
universe and its parse and compliance levels), ``matrix_literal`` (the one
reader for braced matrix literals) and ``extension_registry`` (registered
extension sections and the private ``X-<Owner>-<Name>`` naming rule).
"""

__all__: list[str] = []

# Module contents are imported by concrete schema modules as needed.
