# Active_Inference_Ontology

The repository supplies a [GNN vocabulary bridge](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/de0b739d3d58d6ab953d2cd580bb8cd6d7586f8f/GNN/act_inf_ontology_terms.json)
and a [declared-label audit](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/de0b739d3d58d6ab953d2cd580bb8cd6d7586f8f/GNN/declared-labels.json).
This bridge checks vocabulary provenance for ontology annotations.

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
