# pymcp

pymcp exposes PyMDP through Model Context Protocol and REST. Its GNN
conformance fixture is a single [3×3 gridworld model](https://github.com/ActiveInferenceInstitute/pymcp/blob/1091cf2e65c131236a49d1e9714eb8865250c04c/models/gridworld_3x3.gnn.md).

The [pin on `main`](https://github.com/ActiveInferenceInstitute/pymcp/blob/a879a9f993938f1ebe2569fce5ab525dc0c86969/.github/gnn-pin.json)
read on 2026-12-06 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.1 observation.

The [pin qualified in PR #42](https://github.com/ActiveInferenceInstitute/pymcp/blob/fdd53c44cbaa96d5d72459341cbaac66ce70c1a7/.github/gnn-pin.json) records `v5.4.1` at `1b21e17a2f0b70857d8dfbdd65ee5fe7f015ae91`. The [adoption PR](https://github.com/ActiveInferenceInstitute/pymcp/pull/42) records the local GNN conformance checks.

Earlier v5.4.0 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/pymcp/blob/5ae597c7d39002a0ce9de43b7812bb51b12fccac/.github/gnn-pin.json)
read on 2026-11-30 records GNN `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436`.
The [workflow](https://github.com/ActiveInferenceInstitute/pymcp/blob/5ae597c7d39002a0ce9de43b7812bb51b12fccac/.github/workflows/ci.yml)
and [pointer](https://github.com/ActiveInferenceInstitute/pymcp/blob/5ae597c7d39002a0ce9de43b7812bb51b12fccac/.github/GNN.md)
identify its `gnn-conformance` job.
[pymcp #40](https://github.com/ActiveInferenceInstitute/pymcp/pull/40) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/pymcp/blob/cf58d304228fb7de53bbae3b0f45ed77a9ddddb6/.github/gnn-pin.json)
read on 2026-11-29 records GNN `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332`.
The [workflow](https://github.com/ActiveInferenceInstitute/pymcp/blob/cf58d304228fb7de53bbae3b0f45ed77a9ddddb6/.github/workflows/ci.yml)
and [pointer](https://github.com/ActiveInferenceInstitute/pymcp/blob/cf58d304228fb7de53bbae3b0f45ed77a9ddddb6/.github/GNN.md)
identify its `gnn-conformance` job.

Earlier v5.2.1 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/pymcp/blob/1091cf2e65c131236a49d1e9714eb8865250c04c/.github/gnn-pin.json)
read on 2026-11-29 records GNN `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca`.
The [workflow](https://github.com/ActiveInferenceInstitute/pymcp/blob/1091cf2e65c131236a49d1e9714eb8865250c04c/.github/workflows/ci.yml)
and [pointer](https://github.com/ActiveInferenceInstitute/pymcp/blob/1091cf2e65c131236a49d1e9714eb8865250c04c/.github/GNN.md)
identify its `gnn-conformance` job.

The strict installed GNN reader verified the pin, pointer and one specification.
The repository's `./run.sh gnn` arm then parsed the fixture using the genuine
public VCS installation at that revision. This local gate covers the model
reader and gridworld fixture. [Qualification in PR #37](https://github.com/ActiveInferenceInstitute/pymcp/pull/37)
