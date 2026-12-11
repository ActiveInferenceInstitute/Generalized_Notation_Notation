# Reading a GNN model as a versioned record

A process that consumes GNN specifications can run the reader under its own
pinned Python environment and pass JSON to an application in any language.
The files here show what a consumer can check before using an extracted model.

| Input | Example output | Exit | Interpretation |
| --- | --- | --- | --- |
| [Simple MDP](../../input/gnn_files/discrete/simple_mdp.md) | [Compliant record](compliant.json) | 0 | The required-section and type-check gates both passed. |
| [Incomplete specification](incomplete.md) | [Noncompliant record](noncompliant.json) | 1 | The source was readable. Its digest and validation findings are available. |
| Missing file | [Read error](unreadable.json) | 1 | The CLI reports the exception type and message. There is no source digest or parsed model. |

From the repository root, with the [reader dependencies](../../docs/development/interop_api.md#reader-install-profile) available:

```bash
PYTHONPATH=src python -m gnn.model_record input/gnn_files/discrete/simple_mdp.md
PYTHONPATH=src python -m gnn.model_record examples/model_records/incomplete.md
PYTHONPATH=src python -m gnn.model_record missing-example.md
```

Read the JSON object from stdout. The schema field identifies a readable
model record. The CLI uses a separate error object for missing files and
invalid UTF-8. Error messages can include host-specific paths. The source
digest covers the original bytes, including line endings. The examples were
generated from a source checkout, so the installation's VCS commit is null.
Record the checked-out commit independently when qualifying a source reader.
An installed VCS wheel can supply its distribution commit.

Validate a readable record using the [packaged JSON Schema](../../src/gnn/schemas/model_record.schema.json).
Then check the two gate outcomes and the extraction fields needed for the
intended operation. For instance, a consumer interpreting a transition tensor
needs its axis order and provenance. A passing record schema checks structure.
Claims about tensor interpretation and backend execution require separate
tests. See the [consumer reference](../../docs/development/interop_api.md#model-records-and-model-kinds).
