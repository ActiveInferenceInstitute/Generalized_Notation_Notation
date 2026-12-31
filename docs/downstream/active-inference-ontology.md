# Active_Inference_Ontology

The repository supplies a [GNN vocabulary bridge](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/8ae7cd4bbf15c62954419ec55d04055c1d828956/GNN/act_inf_ontology_terms.json)
and a [declared-label audit](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/8ae7cd4bbf15c62954419ec55d04055c1d828956/GNN/declared-labels.json).
This bridge checks vocabulary provenance for ontology annotations.
GNN's own [ontology source pin](../../src/gnn/ontology/ontology-pin.json)
records `8ae7cd4bbf15c62954419ec55d04055c1d828956`: 17 of 64 declared labels
resolved, 47 unresolved.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/127a5c26b92026d6b7b661721ae0f752d051f7c9/.github/gnn-pin.json)
read on 2026-12-07 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.0 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/ba7a34d5bf16fb834dc00dabd38716ad24121b99/.github/gnn-pin.json)
read on 2026-12-01 records `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436`.
The [ontology workflow](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/ba7a34d5bf16fb834dc00dabd38716ad24121b99/.github/workflows/ontology.yml)
has a dedicated `gnn-conformance` job. GNN's own [ontology source pin](../../src/gnn/ontology/ontology-pin.json)
separately records the ontology content it consumes.
[Active_Inference_Ontology #30](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/pull/30)
records the adoption, its manuscript re-render and its local conformance run. The
earlier [#28](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/pull/28)
changed manuscript render inputs without a re-render and was reverted by
[#29](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/pull/29).

Earlier v5.3.0 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/4642210536aeb6e31696ab1fd0c5ea6e61296f82/.github/gnn-pin.json)
read on 2026-11-29 records `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332`.
The [ontology workflow](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/4642210536aeb6e31696ab1fd0c5ea6e61296f82/.github/workflows/ontology.yml)
has a dedicated `gnn-conformance` job. GNN's own [ontology source pin](../../src/gnn/ontology/ontology-pin.json)
separately records the ontology content it consumes.

Earlier v5.2.1 observation.

The [pin on `main`](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/de0b739d3d58d6ab953d2cd580bb8cd6d7586f8f/.github/gnn-pin.json)
read on 2026-11-29 records `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca`.
The [ontology workflow](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/de0b739d3d58d6ab953d2cd580bb8cd6d7586f8f/.github/workflows/ontology.yml)
has a dedicated `gnn-conformance` job. GNN's own [ontology source pin](../../src/gnn/ontology/ontology-pin.json)
separately records the ontology content it consumes.

The strict importer, bootstrap consistency and generated vocabulary checks
passed locally. The audited vocabulary retained 15 resolved labels among 64
declared labels, with 49 unresolved. The local project also passed 68
regression tests. Its publication receipts were refreshed after the pin and
provenance changed. All four rendered formats reproduced byte for byte.
[Qualification in PR #23](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/pull/23)
