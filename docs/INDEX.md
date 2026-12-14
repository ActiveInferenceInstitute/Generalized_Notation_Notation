# GNN Documentation Index

This is the flat link index. For human onboarding, use [README.md](README.md). For a
short audience map, use [START_HERE.md](START_HERE.md). For curricula, use
[learning_paths.md](learning_paths.md).

For sibling-project consumption, start with [Interoperability](development/interop.md),
[Typed/API contracts](development/interop_api.md), and
[Benchmarks and data provenance](development/interop_research.md).
Open integration work uses the [canonical backlog](../TO-DO.md).

## Start and operate

- [Version map](VERSION_MAP.md)
- [Documentation hub](README.md)
- [Gate and CI run guide](RUN_GUIDE.md) — the eight `./run.sh` arms, the CI lane each mirrors, measured wall time
- [Setup](SETUP.md)
- [Configuration](configuration/README.md)
- [Quickstart](quickstart.md)
- [GNN quickstart tutorial](gnn/tutorials/quickstart_tutorial.md)
- [Pipeline guide](pipeline/README.md)
- [Pipeline scripts](PIPELINE_SCRIPTS.md)
- [Troubleshooting](troubleshooting/README.md)
- [Execution guides](execution/README.md)
- [Framework availability](execution/FRAMEWORK_AVAILABILITY.md)
- [Optional dependencies](dependencies/OPTIONAL_DEPENDENCIES.md)
- [Dependency guides](dependencies/README.md)
- [Deployment](deployment/README.md)

## Language

- [Choose a state-space model and check its first observation](gnn/state_space_models.md)

- [Examples index (exemplar spec files)](../input/gnn_files/INDEX.md)
- [GNN documentation hub](gnn/README.md)
- [GNN overview](gnn/gnn_overview.md)
- [About GNN](gnn/about_gnn.md)
- [Normative syntax](gnn/gnn_syntax.md)
- [Syntax reference](gnn/reference/gnn_syntax.md)
- [File structure](gnn/reference/gnn_file_structure_doc.md)
- [Variable grammar](gnn/language/gnn_variable_grammar.md)
- [Connection grammar](gnn/language/gnn_connection_grammar.md)
- [Examples](gnn/tutorials/gnn_examples_doc.md)
- [Templates](templates/README.md)

## Pipeline and development

- [Source pipeline README](../src/gnn/README.md)
- [Source step index](../src/gnn/STEP_INDEX.md)
- [Architecture reference](gnn/reference/architecture_reference.md)
- [Implementation guide](gnn/integration/gnn_implementation.md)
- [Framework integration](gnn/integration/framework_integration_guide.md)
- [API](api/README.md)
- [Development](development/README.md)
- [Cross-repository workflow contracts](workflows/README.md)
- [Testing](testing/README.md)
- [Security](security/README.md)
- [Performance](performance/README.md)
- [Doc audit](development/docs_audit.py)

## Frameworks and integrations

- [Framework implementations](gnn/implementations/README.md)
- [PyMDP](pymdp/README.md)
- [RxInfer.jl](rxinfer/README.md)
- [ActiveInference.jl](activeinference_jl/README.md)
- [bnlearn](bnlearn/README.md)
- [DisCoPy](discopy/README.md)
- [SymPy](sympy/README.md)
- [MCP](mcp/README.md)
- [LLM](llm/README.md)
- [FEP_Formal (Lean 4)](other/fep_lean/README.md) — Lean ↔ GNN bridge program (contract v0.7); [reviewed companion and custody rules](development/fep_lean_paired_revision.md)
- [GEO_INFER (spatial active inference)](other/geo_infer/README.md) — JSON artifact interchange (categorical, Gaussian, factored); consumer boundary in GEO-INFER-ACT, validation harness in GEO-INFER-TEST
- [Downstream registry](downstream/README.md) — specifications, pins and conformance evidence; [read-only machine projection](downstream/importers.json)

## Visualization, export, and audio tools

- [Visualization](visualization/README.md) and [advanced visualization](advanced_visualization/README.md)
- [D2 diagrams](d2/README.md)
- [Oxdraw GUI](gui_oxdraw/README.md)
- [Export](export/README.md)
- [Apple Pkl serialization](pkl/README.md)
- [Audio](audio/README.md), [Pedalboard](pedalboard/README.md), and [SAPF](sapf/README.md)

## Theory and applications

- [Active Inference](active_inference/README.md)
- [POMDP](pomdp/README.md)
- [Petri nets](petri_nets/README.md)
- [SPM](spm/README.md)
- [Type Inference Zoo](type-inference-zoo/README.md)
- [Cognitive phenomena](cognitive_phenomena/README.md)
- [Research](research/README.md)
- [Exploratory integrations and research material](other/README.md)
- [Tutorials](tutorials/README.md)
- [Learning paths](learning_paths.md)
- [Cross-reference index](CROSS_REFERENCE_INDEX.md)

## Maintainer references

- [Documentation specification](SPEC.md)
- [Documentation review workflow](development/documentation_review.md)
- [Source documentation inventory](development/inventory/README.md)
- [Style guide](style_guide.md)
- [Expected top-level directories](expected_dirs.txt)
- [Architecture decisions](decisions/README.md)
- [Repository standards](standards/README.md)
- [Release management](releases/README.md)
- [Changelog](CHANGELOG.md)
- [Quick reference guide](QUICK_REFERENCE.md)
- [Pipeline template assessment](TEMPLATE_ASSESSMENT.md)
- [Single-sentence overview](single_sentence_overview.md)

## GNN topic indexes

- [Advanced patterns](gnn/advanced/README.md)
- [Integration](gnn/integration/README.md)
- [Operations](gnn/operations/README.md)
- [References](gnn/reference/README.md)

## Manuscript

- [Manuscript sources and rendering](manuscript/README.md)
