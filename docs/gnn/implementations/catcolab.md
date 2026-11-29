# CatColab Framework Implementation

> **GNN Integration Layer**: Categorical / Structural
> **Framework Base**: [CatColab](https://catcolab.org) (Topos Institute) + [AlgebraicJulia](https://algebraicjulia.org)
> **Integration Type**: Interoperability design — manual, via exported JSON
> **Status**: Design document. Not a pipeline backend.
> **Documentation Version**: 1.1

## Status: design document, not a pipeline backend

Read this before following anything below. CatColab is **not** one of the nine Step 11
render backends, and no `catcolab` module exists anywhere in `src/`:

- There is **no CatColab export format**. Step 7 (`src/gnn/export/`) emits JSON, XML, GraphML,
  GEXF, pickle, JSON adjacency list, and plaintext summary/DSL. None of them is a
  CatColab Schema, Stock-and-Flow, Olog, or Petri Net document.
- There is **no CatColab importer**. `src/gnn/catcolab_importer.py` is absent from the
  tree; the command shown later in this document is commented out for that reason.
- Nothing in the pipeline reads from or writes to catcolab.org.

What this document *is*: a conceptual mapping between GNN's numerical Active Inference
constructs and CatColab's categorical logics, plus a manual workflow using GNN's existing
JSON export as the hand-off point. Treat the correspondences below as design intent for a
future integration, not as behavior you can invoke today. The one piece of genuinely
shipped categorical machinery in this space is the DisCoPy backend
([discopy.md](discopy.md)), which does render and execute.

## Overview

CatColab is a collaborative environment for formal scientific modeling using double-categorical theory, developed by the Topos Institute. Unlike the numerical simulation frameworks (PyMDP, JAX, RxInfer), CatColab provides **structural** and **categorical** output — string diagrams, factor graphs, and formally-verified compositional models rather than simulation traces.

GNN and CatColab are **complementary**: GNN specifies the numerical Active Inference parameters; CatColab provides formal model-theoretic verification and composition.

## Architecture

A CatColab integration would touch three pipeline stages. Only the DisCoPy rows are
implemented today; the export row describes a proposed conversion that no code performs:

 | Stage | GNN Module | CatColab Role | Status |
|---|---|---|---|
 | Export (Step 7) | `src/gnn/export/` | GNN JSON → CatColab JSON (Schema/Stock-and-Flow/Olog) | Proposed — convert the existing JSON export by hand |
 | Render (Step 11) | `src/gnn/render/discopy/` | DisCoPy string diagrams (shared categorical foundation) | Implemented |
 | Execute (Step 12) | `src/gnn/execute/discopy/` | Categorical evaluation of circuit structure | Implemented |

## Conceptual Bridges

### GNN Matrices → CatColab Logics

 | GNN Matrix | CatColab Logic | Categorical Role |
|---|---|---|
 | **A** (Likelihood) | Schema | Profunctor from states to observations |
 | **B** (Transition) | Stock-and-Flow | Controlled dynamical system |
 | **C** (Preference) | Regulatory Network | Signed evaluation functor |
 | **D** (Prior) | Olog | Probabilistic initialization |
 | **E** (Habit) | Petri Net | Stochastic policy selection |

### GNN Sections → CatColab Constructs

 | GNN Section | CatColab Equivalent |
|---|---|
 | `StateSpaceBlock` | Objects and types |
 | `Connections` | Morphisms and relations |
 | `Equations` | 2-cells (coherence conditions) |
 | `Parameters` | Instance data |
 | `Annotations` | Olog propositions |

## Installation

CatColab is a web application — no local installation required:

1. Open [catcolab.org](https://catcolab.org)
2. Create a new document (choose logic: Schema, Petri Net, Olog, etc.)
3. Import GNN-generated JSON (see export below)

For the Julia backend (AlgebraicJulia):

```julia
# Julia >= 1.9 required
using Pkg
Pkg.add(["Catlab", "AlgebraicDynamics", "AlgebraicPetri"])
```

## Export GNN → CatColab

Use the [Step 3 fixture preparation](../operations/gnn_tools.md#gnn-export-formats)
to create the parsed model under `$work_dir/out`. Select the generic JSON
writer in Step 7:

```bash
uv run --frozen --no-sync python src/gnn/7_export.py \
  --target-dir "$work_dir/models" --output-dir "$work_dir/out" --formats json
```

Read `pomdp_gridworld_3x3_json.json` under the model's `7_export_output/`
subdirectory. Use its variables and connections to build the corresponding
model in CatColab with the guide below. The JSON uses GNN's generic export
schema. Construct and review the corresponding CatColab schema separately.

**Logic selection guide:**

 | GNN Model Type | Choose CatColab Logic |
|---|---|
 | Perception-only POMDP | Schema |
 | Full POMDP with dynamics | Stock-and-Flow Diagram |
 | Multi-agent system | Regulatory Network |
 | Discrete action selection | Petri Net |
 | Ontology-annotated | Olog |

## Import CatColab → GNN

Use the CatColab document as a reference when authoring a GNN model manually.
Translate its objects and morphisms using the mapping above, then validate
the resulting GNN file with the [GNN validator](../operations/gnn_tools.md#gnn-validator).

## Telemetry Output

DisCoPy/CatColab execution produces structural (not numerical) telemetry:

```json
{
  "circuit_info": {
    "num_morphisms": 12,
    "num_objects": 5,
    "diagram_type": "monoidal",
    "composition_valid": true
  },
  "categorical_summary": {
    "objects": ["HiddenState", "Observation", "Policy"],
    "morphisms": ["A_likelihood", "B_transition", "G_efe"]
  }
}
```

## Correlation Results

CatColab/DisCoPy provides structural output only and is **excluded** from numerical cross-framework correlation analysis.

## Source Code Connections

 | Stage | Module | Key Function |
|---|---|---|
 | Export | [discopy_renderer.py](../../../src/gnn/render/discopy/discopy_renderer.py) | `render_gnn_to_discopy()` |
 | Execute | [discopy_executor.py](../../../src/gnn/execute/discopy/discopy_executor.py) | `execute_discopy_script()` |
 | Analysis | [analyzer.py](../../../src/gnn/analysis/discopy/analyzer.py) | `generate_analysis_from_logs()` |

## Deep Dive

Full categorical bridge documentation: **[docs/other/catcolab/catcolab_gnn.md](../../../docs/other/catcolab/catcolab_gnn.md)**

## Improvement Opportunities

 | ID | Area | Description | Impact |
|---|---|---|---|
 | C-1 | Export | CatColab JSON schema not yet formally validated | Medium |
 | C-2 | Import | No CatColab→GNN importer exists (planned) | Medium |
 | C-3 | Analysis | DisCoPy analyzer only outputs 2 structural diagrams | Low |

## See Also / Next Steps

- **[Cross-Framework Methodology](../integration/framework_integration_guide.md)**: Details on the correlation methodology and benchmarking metrics.
- **[Architecture Reference](../reference/architecture_reference.md)**:
  Deep dive into the pipeline orchestrator and module integration.
- **[GNN Implementations Index](README.md)**: Return to the master framework implementer manifest.
- **[Back to GNN START_HERE](../../START_HERE.md)**
