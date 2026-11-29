# pymcp

pymcp exposes PyMDP through Model Context Protocol and REST. Its GNN
conformance fixture is a single [3×3 gridworld model](https://github.com/ActiveInferenceInstitute/pymcp/blob/1091cf2e65c131236a49d1e9714eb8865250c04c/models/gridworld_3x3.gnn.md).

The [pin on `main`](https://github.com/ActiveInferenceInstitute/pymcp/blob/1091cf2e65c131236a49d1e9714eb8865250c04c/.github/gnn-pin.json)
read on 2026-11-29 records GNN `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca`.
The [workflow](https://github.com/ActiveInferenceInstitute/pymcp/blob/1091cf2e65c131236a49d1e9714eb8865250c04c/.github/workflows/ci.yml)
and [pointer](https://github.com/ActiveInferenceInstitute/pymcp/blob/1091cf2e65c131236a49d1e9714eb8865250c04c/.github/GNN.md)
identify its `gnn-conformance` job.

The strict installed GNN reader verified the pin, pointer and one specification.
The repository's `./run.sh gnn` arm then parsed the fixture using the genuine
public VCS installation at that revision. This local gate covers the model
reader and gridworld fixture. [Qualification in PR #37](https://github.com/ActiveInferenceInstitute/pymcp/pull/37)
