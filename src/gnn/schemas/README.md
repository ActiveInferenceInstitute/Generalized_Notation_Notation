# GNN Schema Definitions

Schema files defining the structural contracts for valid GNN models across multiple serialization formats.

## Included Schemas

| File | Format | Purpose |
|------|--------|---------|
| `json.json` | JSON Schema | Primary validation schema |
| `yaml.yaml` | YAML | YAML format validation |
| `xsd.xsd` | XML Schema | XML format validation |
| `proto.proto` | Protocol Buffers | Binary format definition |
| `asn1.asn1` | ASN.1 | Formal notation schema |
| `pkl.pkl` | PKL | Textual Apple PKL DSL serialization reference |

## Python leaves

| Module | Purpose |
|--------|---------|
| `section_contract.py` | Canonical section universe and required/optional classification |
| `extension_registry.py` | Registered extension sections, the private `X-<Owner>-<Name>` naming rule and `classify_section` |

Both import only the standard library. `extension_registry.registry_document()`
returns the registry as one `gnn-extension-sections/v1` document. See [extension sections](../../../docs/gnn/reference/gnn_syntax.md#extension-sections).

## Usage

Schemas are loaded by `gnn/schema_validator.py` during Steps 5–6 (type checking and validation).

## See Also

- [Parent: gnn/README.md](../README.md)
- [AGENTS.md](AGENTS.md) — Architecture documentation
