# Active_Fedference

Active_Fedference studies federated active inference with discrete categorical
models. The [sentinel model](https://github.com/ActiveInferenceInstitute/Active_Fedference/blob/18ce8e52b558fccef84a8e23e9c750fd18791411/src/fedference/models/sentinel.gnn.md)
is its single standard GNN specification. The moving-observer, hierarchy,
hybrid-tracking and FedGVI-sites documents use Fedference's extension format.

The [importer pin on `main`](https://github.com/ActiveInferenceInstitute/Active_Fedference/blob/051c24fa5f53ffec1dc40e4a085c8f172089864e/.github/gnn-pin.json)
read on 2026-11-29 records `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332`.
The [`gnn-shard` workflow job](https://github.com/ActiveInferenceInstitute/Active_Fedference/blob/051c24fa5f53ffec1dc40e4a085c8f172089864e/.github/workflows/ci.yml)
keeps importer conformance separate from the locked runtime revision.

Earlier v5.2.1 observation.

The [importer pin on `main`](https://github.com/ActiveInferenceInstitute/Active_Fedference/blob/18ce8e52b558fccef84a8e23e9c750fd18791411/.github/gnn-pin.json)
read on 2026-11-29 records `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca`.
The [`gnn-shard` workflow job](https://github.com/ActiveInferenceInstitute/Active_Fedference/blob/18ce8e52b558fccef84a8e23e9c750fd18791411/.github/workflows/ci.yml)
keeps importer conformance separate from the locked runtime revision.

The installed reader verified the published pin, pointer and sentinel. The
local CPython 3.12.15 runtime profile passed 222 tests with its independently
pinned backend and locked parser dependencies, including scientific and
structured-model tests and the project’s model CLI and PyMDP integration.
[Qualification in PR #45](https://github.com/ActiveInferenceInstitute/Active_Fedference/pull/45)
