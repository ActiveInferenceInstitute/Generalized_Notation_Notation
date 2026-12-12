# ActiveInferenceCategoryTheory

The [learner perception model](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/e86f53cfcb5c2d618dd74c78e6800b2a2b72a274/gnn/learner_perception_model.md)
and the [model-mapping template](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/e86f53cfcb5c2d618dd74c78e6800b2a2b72a274/gnn/map_the_model.template.md)
support active inference and category theory course materials. The learner
model is the input to the owned parser gate. The template is an authoring aid.

The [reviewed pin](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/305130700b3fa027e343b84def943dfaf4b0f2ea/.github/gnn-pin.json)
explicitly names the learner model. On 2026-12-12 the v6.0.0 reader
type-checked that one file and validated the pointer. The registry counts
this model even though its filename ends in `.md` instead of `.gnn.md`.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/9245f192aefd3b7bb608a4de6eb61f43d6c517ff/.github/gnn-pin.json)
read on 2026-12-06 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.1 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/3a795b88de6e8251d05d675decf1dbd24636c710/.github/gnn-pin.json)
read on 2026-12-03 records `v5.4.1` at `1b21e17a2f0b70857d8dfbdd65ee5fe7f015ae91`.
The [docs workflow](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/3a795b88de6e8251d05d675decf1dbd24636c710/.github/workflows/docs.yml)
defines the combined `gate` job. Local qualification checked the documentation,
passed all 30 authored gate tests, and returned a strict learner-model verdict.
[Adoption PR #27](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/pull/27)

Earlier v5.4.0 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/605c07d19296dd27a24ef8874b6cf1c9c6fc17ab/.github/gnn-pin.json)
read on 2026-11-30 records `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436`.
The [docs workflow](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/605c07d19296dd27a24ef8874b6cf1c9c6fc17ab/.github/workflows/docs.yml)
defines a combined `gate` job with a pinned GNN conformance step.
[ActiveInferenceCategoryTheory #26](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/pull/26) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/6fa1b74b84d5f0ab72da53854117f7ed99a0d2ca/.github/gnn-pin.json)
read on 2026-11-29 records `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332`.
The [docs workflow](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/6fa1b74b84d5f0ab72da53854117f7ed99a0d2ca/.github/workflows/docs.yml)
defines a combined `gate` job with a pinned GNN conformance step.

Earlier v5.2.1 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/e86f53cfcb5c2d618dd74c78e6800b2a2b72a274/.github/gnn-pin.json)
read on 2026-11-29 records `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca`.
The [docs workflow](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/e86f53cfcb5c2d618dd74c78e6800b2a2b72a274/.github/workflows/docs.yml)
defines a combined `gate` job with a pinned GNN conformance step.

The installed reader verified the pin and workflow pointer. Separately, the
local `./run.sh all` gate checked docs and metadata, ran 30 gate tests and
parsed and type-checked the learner model against pinned GNN source. Its
model evidence is syntax and type checking.
[Qualification in PR #21](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/pull/21)
