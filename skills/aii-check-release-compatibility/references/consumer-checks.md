# Compare producer and consumer revisions

## Establish identities and compatibility constraints

1. Record producer tag, resolved source commit, asset digests and release notes. Confirm that source and archive identities match the release's documented custody model.
2. For each consumer, record the current revision, committed pin file and its schema, runtime constraints, lock, installation method, model kinds, and requested capabilities. Keep the candidate and current versions in separate environments.
3. Read the consumer's native conformance gate. A GNN importer might use a GNN pin and `gnn.importers check`, a runtime package adapter, an artifact interchange contract, or the formal bridge's paired owner hashes. Select the protocol the consumer actually declares. [GNN downstream guide](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/docs/gnn/integration/downstream_adoption.md)

## Check the current and candidate rows

| Consumer pattern | Verify |
|---|---|
| PyMDP GNN bridge | Inspect `.github/gnn-pin.json`, use the consumer's `./gate.sh gnn`, and identify what executed from its native round-trip test. Keep the existing single-factor, single-modality scope and declared tensor orientation. [PyMDP pin](https://github.com/ActiveInferenceInstitute/pymdp/blob/1c160ae37133c4002689d1334ff69696354995fd/.github/gnn-pin.json) · [PyMDP interoperability](https://github.com/ActiveInferenceInstitute/pymdp/blob/1c160ae37133c4002689d1334ff69696354995fd/docs-mkdocs/guides/gnn-interoperability.md) |
| FEP_Formal bridge | Resolve both source owners from its canonical custody file. Check the exact source-pair manifest and the requested native proof or computation receipt, such as the scoped Q7 probe. [FEP_Formal bridge](https://github.com/ActiveInferenceInstitute/fep_formal/blob/2c013aaf8797791644d837c5d8396e446cf7b529/docs/design/gnn-bridge/README.md) |
| AILM delivery | Separate an installed compatibility probe, optional GNN conformance, native formal gate, and publication acceptance. Check version parity across package, citation and manuscript configuration where the release checklist calls for it. [AILM release checklist](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/4362573bdd4f6738f06b634a0e70f180d3b8062d/docs/method/release_checklist.md) |

Repeat the affected check under a proposed pin only in an isolated candidate environment. Keep parser output, native conformance, numerical replay, supported Python/platform combinations and publication eligibility in separate result columns. Read any skip or optional backend result. A runtime carries each consumer's actual version constraints and lock, including Julia or Lean where declared.

## Compare an old model through a new consumer

Freeze one valid previously shipped model, its previously observed output, and the current native gate. Change only the proposed consumer installation first. Compare exact record identities before comparing numerical values. Then try a known unsupported layout to confirm that the consumer still refuses it. Separate a new backend default, a rejected input, and an output delta within tolerance in the report.

## Interpret a candidate that skips part of the gate

Compare one fixture digest under the old and proposed pins. Suppose both parse successfully and the proposed environment skips the native backend. Record one observed candidate parse result and an unavailable candidate numeric result. A smaller parser-only change can be considered for a consumer that requires just that capability. A consumer that declares posterior parity still needs a completed native comparison under the proposed pin.
