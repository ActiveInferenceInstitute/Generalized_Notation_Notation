# Validate with the standalone GNN release

## Establish the model and runtime

1. Record the author repository, source revision, document path and digest. Record the declared model kind, model syntax version, and parser release separately. For an importing repo, start from its exact pin or source-pair contract and use its native conformance gate. The instructions below use the standalone GNN release as an exemplar.
2. Read the declared state space, axes, connections, time, and initial parameters. Find where the model documents normalization and category order. Compare required sections and accepted conventions with the pinned syntax guide. Note any structural contract or runtime assumption the parser alone cannot establish.
3. For the standalone GNN v6.0.0 example at revision `574a43ed25670d52e1e6c0a8418ab25cb2f47041`, use the release checkout's root and locked Python 3.14 environment. Start with a maintained fixture.

```sh
uv sync --frozen --python 3.14
uv run --frozen --no-sync gnn preflight
uv run --frozen --no-sync gnn validate input/gnn_files/discrete/actinf_pomdp_agent.md --strict
```

Use `gnn validate --strict` on the user model after the fixture. Put only intended files in the input directory for a multi-file check. For the parser and type-checker pipeline, choose an isolated output directory and select steps `3,5` as in the GNN course lab. Retain the report and the exact exit status. [GNN quickstart](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/docs/quickstart.md) · [GNN syntax](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/docs/gnn/gnn_syntax.md) · [Downstream adoption](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/docs/gnn/integration/downstream_adoption.md)

## Separate parser success from an executable model

Pair a strict-parser pass with a documented backend that accepts fewer constructs or requires a particular array shape. Record parser and backend admission as two checks. Preserve the native diagnostic from a wrong axis or unsupported field, and stop before running the backend if its documented requirements are unmet.

## Check a well-formed declaration against its model meaning

For a model with two states and two actions, equal axis lengths can hide exchanged state and action axes. Preserve the declaration's labels and use an independent expected transition for one known current-state/action pair. A passing structural check still applies to the input the parser inspected. Compare the model's semantic orientation at the typed or native stage that exposes those axes before interpreting its probabilities.
