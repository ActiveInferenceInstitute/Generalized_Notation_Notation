---
name: aii-validate-gnn
description: "Strictly validate or type-check a Generalized Notation Notation model, resolve model-kind and parser-version mismatches, or distinguish validation from backend execution."
---


# Validate a GNN model

Use this workflow for a model declared in Generalized Notation Notation. The [course GNN syntax lab](https://github.com/ActiveInferenceInstitute/courses/blob/86eeddc24e8ce491a628be59a5ed732ede608d2e/course_development/gnn/01_gnn_syntax/lab.md) teaches how a generative model's declarations, parameter values, and observation axes fit together. For terminology, see `cognitive/generative_model`. [Cognitive generative model](https://github.com/ActiveInferenceInstitute/cognitive/blob/ed2259834f590634ee69590824c0e89e2423dda3/knowledge_base/cognitive/generative_model.md)

## Procedure

1. Record the model path and source digest alongside the parser release. For a downstream importer, use its exact pin or source-pair contract and native conformance gate.
2. Read the model kind, states, observation axes, topology, and normalization convention. Verify a maintained fixture before running the user model.
3. Apply strict validation and record the parser, type checker and execution outcomes at their actual evidence levels.

## Read diagnostics and qualify the result

- Resolve the first source diagnostic, then rerun on the same pin. Preserve failed and repaired inputs separately if reporting both. Distinguish an incomplete declaration, invalid parameter shape or orientation, and backend rejection.
- Treat optional preflight warnings and missing runtimes as separate findings. For a requested execution, identify a public renderer for that model kind, then check whether the intended runner completed on this model. An unsupported renderer, missing dependency, or rendered script without an execution receipt leaves native execution unverified.
- Report parser, type checker, renderer, native executor, and numerical comparison separately. Include relevant warnings, output paths, and revision-specific scope. An independently verified runtime comparison can follow `aii-compare-inference`.

## Stop at the last observed stage

The retained strict parser fixture reports 13 variables and 11 connections. Accept those counts for the recorded specification and parser. For a request to compare numerical posteriors, carry the model identity forward into a verified renderer and native execution with the same input and declared axes.

Record one verdict per requested stage with the tool revision, input digest, exit status and first meaningful diagnostic. A successful stage leaves any downstream skipped or missing stages unverified. Resolve a model error on a copy and retain the original output when reporting the difference.

## First check

Use the maintained strict-parser fixture and return the recognised topology, effective parser version and diagnostics. Then inspect the user's axes and intended backend separately. A model with plausible dimensions and exchanged semantic axes needs an independent orientation check before numerical comparison. If the renderer is unavailable, report the observed structural verdict and leave execution unverified.

## Choose a reference

- [Validate with the standalone GNN release](references/standalone-validation.md). Open for the pinned parser, strict fixture command, and the parser-and-type-check pipeline.

## Inputs

- GNN document or exemplar and model kind
- Owning repository and consumer parser pin if applicable

## Expected outputs

- Strict parser and type-check diagnostics
- Source and runtime record with separate backend execution status

## Sources

- <https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/docs/quickstart.md>
- <https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/docs/gnn/gnn_syntax.md>
- <https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/docs/gnn/integration/downstream_adoption.md>
- <https://github.com/ActiveInferenceInstitute/courses/blob/86eeddc24e8ce491a628be59a5ed732ede608d2e/course_development/gnn/01_gnn_syntax/lab.md>
