# courses

The [GNN syntax module](https://github.com/ActiveInferenceInstitute/courses/tree/289a8cdd39853f5f650d19541bda71775f5b6f21/course_development/gnn/01_gnn_syntax)
teaches the notation using a lab and maintained model examples. Its
[model guide](https://github.com/ActiveInferenceInstitute/courses/blob/289a8cdd39853f5f650d19541bda71775f5b6f21/course_development/gnn/01_gnn_syntax/models/README.md)
records the provenance of the exemplars.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/courses/blob/51dc57e9f49a2fc9da2c1ce00649a2348495dbdf/.github/gnn-pin.json)
read on 2026-12-07 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.1 observation.

The [pin qualified in PR #50](https://github.com/ActiveInferenceInstitute/courses/blob/129fc665c8e3418aaef0ab50c85b29520f1b56c7/.github/gnn-pin.json) records `v5.4.1` at `1b21e17a2f0b70857d8dfbdd65ee5fe7f015ae91`. The [adoption PR](https://github.com/ActiveInferenceInstitute/courses/pull/50) records the local GNN conformance checks.

Earlier v5.4.0 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/courses/blob/4bf57868b53c0c5aded8a94e980814cad79661f5/.github/gnn-pin.json)
read on 2026-11-30 records `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436`.
The [CI workflow](https://github.com/ActiveInferenceInstitute/courses/blob/4bf57868b53c0c5aded8a94e980814cad79661f5/.github/workflows/ci.yml)
declares a dedicated `gnn-conformance` job.
[courses #47](https://github.com/ActiveInferenceInstitute/courses/pull/47) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/courses/blob/4249337a5d094d0b95b0859ffc4f5c5f56122d5d/.github/gnn-pin.json)
read on 2026-11-29 records `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332`.
The [CI workflow](https://github.com/ActiveInferenceInstitute/courses/blob/4249337a5d094d0b95b0859ffc4f5c5f56122d5d/.github/workflows/ci.yml)
declares a dedicated `gnn-conformance` job.

Earlier v5.2.1 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/courses/blob/289a8cdd39853f5f650d19541bda71775f5b6f21/.github/gnn-pin.json)
read on 2026-11-29 records `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca`.
The [CI workflow](https://github.com/ActiveInferenceInstitute/courses/blob/289a8cdd39853f5f650d19541bda71775f5b6f21/.github/workflows/ci.yml)
declares a dedicated `gnn-conformance` job.

The exact Git-installed GNN reader verified the pin, pointer and one declared
specification. The repository's local `./run.sh gnn` tested five course
models, with separate guarded source and installed parser results. The focused
conformance test run reported 17 passed and one skipped. The model checks
cover parsing, syntax and types. [Qualification in PR #39](https://github.com/ActiveInferenceInstitute/courses/pull/39)
