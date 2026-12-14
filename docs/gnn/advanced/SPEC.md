# Specification: Advanced GNN Documentation

## Scope
The `docs/gnn/advanced/` subtree documents GNN features and patterns that
sit above the core specification: multi-agent models, hierarchical inference,
neurosymbolic LLM integration, and the Active Inference ontology system.

## Contents
| File | Purpose |
|------|---------|
| `README.md` | Entry point + navigation |
| `irregular_sampling.md` | Derivation and reproducible Python example for a passive linear diffusion |
| `irregular_sampling.html` | Offline comparison of filtering and smoothing across a missing reading |
| [Clocked detector](clocked_detector.md) · [finite model](clocked_projection.md) | Forecast a continuous signal behind a Markov link and test the loss from replacing the signal with a sign chain |
| `threshold_observations.md` | Scheduled silence and conditional information from a second report |
| `threshold_observations.html` | Offline comparison of loss rates, correlated readings and action probabilities |
| [AA](sign_aa.md) · [AB](sign_ab.md) · [BA](sign_ba.md) · [BB](sign_bb.md) | Native finite sign likelihoods for the fixed instrument sequences |
| `advanced_modeling_patterns.md` | Patterns: hierarchical, multi-modal, coupled agents |
| `gnn_multiagent.md` | Multi-agent GNN specification and encoding |
| `gnn_ontology.md` | Active Inference ontology mapping rules |
| `ontology_system.md` | Ontology system architecture |
| `gnn_llm_neurosymbolic_active_inference.md` | LLM + Active Inference integration |

## Versioning
All documents in this subtree inherit the bundle version from
[`docs/gnn/SPEC.md`](../SPEC.md). Individual docs may pin specific feature
versions in their frontmatter when describing pre-release extensions.

## Status
Maintained. Cross-referenced from `docs/gnn/README.md` and
`docs/gnn/AGENTS.md`. Every document links back to the parent index.
