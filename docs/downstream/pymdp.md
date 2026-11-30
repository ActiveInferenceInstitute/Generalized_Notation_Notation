# pymdp

This fork carries [GNN bridge code](https://github.com/ActiveInferenceInstitute/pymdp/blob/f207f555c6879404656eb2d4ff020e889e01a17c/pymdp/gnn.py)
and a [model publication example](https://github.com/ActiveInferenceInstitute/pymdp/blob/f207f555c6879404656eb2d4ff020e889e01a17c/examples/gnn/publish_gnn_spec.py)
for exchanging PyMDP model descriptions with GNN. The active pin records
the bridge's upstream parser revision and declares zero standalone specifications.

The [pin on `master`](https://github.com/ActiveInferenceInstitute/pymdp/blob/e484f7c0861545211a700797f18c18d925601bb4/.github/gnn-pin.json)
read on 2026-11-30 records `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436`.
The [pointer](https://github.com/ActiveInferenceInstitute/pymdp/blob/e484f7c0861545211a700797f18c18d925601bb4/.github/GNN.md)
names the maintained local `./gate.sh gnn` arm.
[pymdp #34](https://github.com/ActiveInferenceInstitute/pymdp/pull/34) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

The [pin on `master`](https://github.com/ActiveInferenceInstitute/pymdp/blob/d275320cd098274db900d7a53695ecd43023bcc9/.github/gnn-pin.json)
read on 2026-11-29 records `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332`.
The [pointer](https://github.com/ActiveInferenceInstitute/pymdp/blob/d275320cd098274db900d7a53695ecd43023bcc9/.github/GNN.md)
names the maintained local `./gate.sh gnn` arm.

Earlier v5.2.1 observation.

The [pin on `master`](https://github.com/ActiveInferenceInstitute/pymdp/blob/f207f555c6879404656eb2d4ff020e889e01a17c/.github/gnn-pin.json)
read on 2026-11-29 records `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca`.
The [pointer](https://github.com/ActiveInferenceInstitute/pymdp/blob/f207f555c6879404656eb2d4ff020e889e01a17c/.github/GNN.md)
names the maintained local `./gate.sh gnn` arm.

The strict importer and pointer checks passed. A separate native run of
`python -m unittest test.test_gnn_bridge` passed all 32 fork-local bridge
tests with the reviewed public GNN source. Those results apply to the tested
fork checkout. Upstream PyMDP distribution releases have separate ownership.
[Qualification in PR #29](https://github.com/ActiveInferenceInstitute/pymdp/pull/29)
