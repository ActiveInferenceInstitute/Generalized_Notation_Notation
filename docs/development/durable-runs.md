# Durable runs and reproducible inputs

A run ID identifies one invocation. Its `gnn-run-v2` hash identifies the
canonical relative model paths and file contents, effective arguments, selected
steps, pipeline/input configuration and live child runtime configuration.
Output locations, logging choices and invocation IDs do not change that hash.
Renaming or adding a supported model does.

`gnn reproduce` validates the complete saved input inventory, configuration
and resolved step selection before dispatch. Changed or deleted sources,
changed runtime configuration, malformed history and unbound records without
verifiable identity are rejected. Create a new indexed run for unbound history;
a digest refresh is not reproduction of the old run. Sources and configuration
must remain stable during execution; final summary publication rechecks them.

A session reuses DONE only when source, family/framework/profile, acceptance
policy and complete output artifact bytes still match. Unbound DONE entries (records without a verifiable identity)
rerun. Interrupted RUNNING units resume, and cleanup protects artifacts
referenced by DONE units, including resolved aliases and descendants. One
writer must own a session/output directory at a time: atomic checkpoint
replacement does not provide a cross-process execution lock.

Manifest index schema 3.2 verifies the complete discovered artifact inventory,
stream identities and top-level summary provenance, and adds the binary-artifact
inventory (`binary_artifacts`, `binary_count`). Missing entries, duplicate
identities, escapes and inconsistent traces fail validation. A schema 3.1 index
is still accepted, with binary artifacts on disk reported as unrecorded; indexes
below schema 3.1 require explicit re-emission. Individual files are published atomically; a
crash across several manifest writes can require re-emission. Directory-only
verification remains an explicitly narrower fallback.

Three run-level JSON Schemas (draft 2020-12) describe the retained evidence a consumer
binds to: `run_summary_identity` for the identity fields of the execution
summary, `run_manifest_index` for index schema 3.2 (the verified index, or the
failed index written when terminal evidence is rejected) and `run_replay` for
the `gnn.run_replay/v1` receipt that `replay_run_manifest` returns and
`gnn replay --json` prints under `data`. They ship in the `gnn.schemas`
package; `gnn.pipeline.receipt_schemas.receipt_schema(name)` loads one and
`summary_sha256(summary)` computes the index's `provenance.summary_sha256`.
That module and the `gnn.pipeline` package root import only the standard
library. Tests validate the documents of a real run against each schema.

Step 11 also publishes `render_processing_summary`. To pin the original
receipt, retain the SHA-256 of `11_render_output/render_processing_summary.json`
from the trusted run's Step 11 `artifacts` inventory. Pass it as
`receipt_sha256` to [verify one render](../../src/gnn/render/README.md#verify-one-render).
This digest covers the file bytes. The configuration digest and the run
summary's `summary_sha256` cover different inputs.

Container review normalizes numeric root identities and sensitive mount paths.
Compose export preserves reviewed capabilities, network/PID/IPC settings and
named volumes; output arguments match their writable mount. These are static
plan checks. They do not validate an image or deployment.

Implementation: [session acceptance](../../src/gnn/pipeline/session_acceptance.py),
[run identity](../../src/gnn/pipeline/hasher.py),
[manifest verification](../../src/gnn/pipeline/run_manifest.py),
[receipt schemas](../../src/gnn/pipeline/receipt_schemas.py), and
[container plans](../../src/gnn/pipeline/container_plan.py).
