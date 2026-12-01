"""The reader/core layer of ``gnn`` and its frozen upward-alias allowlist.

Shared by ``test_core_layering.py`` (the core-layer ratchet) and
``test_dependency_direction.py`` (the reciprocal-pair ratchet).
"""

from __future__ import annotations

#: Top-level ``gnn`` groups of the reader/core layer: model parsing,
#: extraction, schemas and contracts, type checking and validation, the model
#: record and importer pins, and the shared ``gnn.utils`` infrastructure. A core
#: package imports only core packages. ``ontology`` is here because the model
#: record and the reader profile read its bridge, and it imports only
#: ``gnn.utils``. ``gnn.capabilities`` is not: it describes the runtime (renderer
#: inventory, receipt schemas) and so sits above the core.
CORE_PACKAGES: frozenset[str] = frozenset(
    {
        "extract",
        "frameworks",
        "importers",
        "model_record",
        "ontology",
        "parsers",
        "rxinfer_bridge",
        "rxinfer_interchange",
        "schema",
        "schema_validator",
        "schemas",
        "type_checker",
        "types",
        "utils",
    }
)

#: Upward alias modules: the only core modules that import a runtime
#: package. Each re-exports objects whose implementation moved to
#: ``gnn.pipeline`` because it reads the pipeline step registry, and holds no
#: logic. ``src/gnn/main.py`` (an FEP custody contract file) imports the step
#: dependency and validator paths, and the frozen ``gnn.utils`` export surface
#: names the template and validator. The mapping may only shrink: delete a
#: row when its alias goes.
UPWARD_ALIASES: dict[str, str] = {
    "gnn.utils.pipeline_orchestration.pipeline_step_dependencies": (
        "gnn.pipeline.step_dependencies"
    ),
    "gnn.utils.pipeline_orchestration.pipeline_template": "gnn.pipeline.step_script",
    "gnn.utils.pipeline_orchestration.pipeline_validator": (
        "gnn.pipeline.step_prerequisites"
    ),
}
