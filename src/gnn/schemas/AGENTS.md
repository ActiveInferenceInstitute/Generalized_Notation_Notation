# GNN Schema Definitions

## Overview

Contains schema definitions for GNN model validation in multiple serialization formats. These schemas define the structural contracts that valid GNN files must conform to.

## Architecture

```
schemas/
├── __init__.py     # Package marker
├── json.json       # JSON Schema for GNN model validation
├── yaml.yaml       # YAML schema definition
├── xsd.xsd         # XML Schema Definition for GNN XML format
├── proto.proto      # Protocol Buffers schema
├── asn1.asn1        # ASN.1 schema definition
├── pkl.pkl          # PKL DSL schema reference
├── run_summary_identity.schema.json  # Run execution summary identity
├── run_manifest_index.schema.json    # Run manifest index 3.2
├── run_replay.schema.json            # gnn.run_replay/v1 receipt
├── section_contract.py               # Section universe (stdlib leaf)
└── extension_registry.py             # Extension-section registry (stdlib leaf)
```

## Extension-section registry

`extension_registry.py` classifies every `## <name>` heading as `contract`,
`registered`, `private` (`X-<Owner>-<Name>`) or `unregistered`, and holds the
reviewed table of registered extension sections (name, owner, purpose,
optional schema reference). Register a section by adding an `ExtensionSection`
entry; `registration_problems` states the rules and
`tests/gnn/test_extension_registry.py` applies them to every entry. Do not
register a section another project defines without that project's request.
Parsers keep every extension section verbatim whatever its class.

## Purpose

- **Validation anchors** — Used by `gnn/schema_validator.py` to validate parsed models.
- **Format contracts** — Define the expected structure for each serialization format.
- **Cross-format consistency** — Ensure semantic equivalence across JSON, YAML, XML, PKL, and binary pickle representations.

## Usage

Schemas are loaded by the validation pipeline (Steps 5–6) and referenced during export (Step 7) to ensure output conformity.

## Parent Module

See [gnn/AGENTS.md](../AGENTS.md) for the overall GNN processing architecture.

**Version**: [pyproject.toml](../../../pyproject.toml) (canonical)
