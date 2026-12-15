---
name: aii-check-release-compatibility
description: "Review a new GNN or Institute software release against an importing repo, find pin drift, and qualify compatible consumer runtimes before recommending an update."
---


# Check release and consumer compatibility

Use this workflow when a release or toolchain upgrade affects an importer. Set a compatibility goal for each consumer, such as source parse and K-dimensional array parity, generated program replay, or exact Lean/GNN bridge proof under a new source pair.

## Procedure

1. Pin the release and asset digests, then identify the consumer revision, pin file, dependencies, installation method, and requested model capability.
2. Run the declared conformance check in separate current and candidate environments. Record what the gate actually exercised, including optional backends or skips.
3. Compare outcomes from equivalent fixtures. Keep parser acceptance, numerical agreement, formal proof, and publication status as separate findings.

## Decide the proposed update

Identify the supported version range, observed capability, exact tested pair, release constraint, and remaining gaps. For a version bump, the reviewed candidate should couple pin, lock, compatibility tests and changed documentation to the same consumer revision. When a required native runtime or asset is unavailable, preserve the last reviewed pin for published guidance and describe which check would permit reevaluation.

## Compare the exact source pairs

For a proposed parser upgrade in a PyMDP consumer, retain the consumer checkout and capability, current and candidate parser IDs, the fixed input digest and the exact native test selected by the consumer. Report separate results for parsing and for comparing beliefs. Check that both executions use the declared tensor axes and tolerance before evaluating a numeric difference.

A passing baseline and a failing candidate under equivalent conditions identify a candidate-specific compatibility issue for that fixture. If the baseline also fails, first locate the common fixture or runtime problem. If the native backend is skipped, retain any parser finding and mark the native comparison unavailable.

## First check

Run the same native GNN fixture through one consumer under its old and proposed pins. Return two source-pair records and a comparison at the declared tolerance. If the candidate parser accepts the fixture but the bridge skips native execution, record the parse result and leave numerical compatibility open. Keep the previous recommendation until the skipped check is measured.

## Choose a reference

- [Compare producer and consumer revisions](references/consumer-checks.md). Open for the PyMDP, FEP Formal, and AILM compatibility checks.

## Inputs

- Producer candidate and consumer identities
- Existing consumer pin or source-pair contract
- Consumer model fixtures and documented gates

## Expected outputs

- Compatibility matrix with observed scope
- Update recommendation with pass, fail, and unavailable evidence

## Skill prerequisites

- aii-validate-gnn

## Sources

- <https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/docs/gnn/integration/downstream_adoption.md>
- <https://github.com/ActiveInferenceInstitute/pymdp/blob/1c160ae37133c4002689d1334ff69696354995fd/.github/gnn-pin.json>
- <https://github.com/ActiveInferenceInstitute/pymdp/blob/1c160ae37133c4002689d1334ff69696354995fd/docs-mkdocs/guides/gnn-interoperability.md>
- <https://github.com/ActiveInferenceInstitute/fep_formal/blob/2c013aaf8797791644d837c5d8396e446cf7b529/docs/design/gnn-bridge/README.md>
- <https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/4362573bdd4f6738f06b634a0e70f180d3b8062d/docs/method/release_checklist.md>
