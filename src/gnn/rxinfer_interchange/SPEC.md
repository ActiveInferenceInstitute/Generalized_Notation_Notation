# RxInfer interchange specification

## Public contract

[`gnn.rxinfer_bridge`](../rxinfer_bridge.py) preserves `GRAPH_SPEC_FORMAT`,
`MARGINALS_FORMAT`, `GraphVariable`, `GraphEdge`, `GraphCPT`, `GraphSpec`,
`load_graphspec`, `load_graphspec_file`, `parse_gnn_subset`,
`render_gnn_subset`, `emit_rxinfer_jl`, `parse_marginals` and `write_marginals`.
Signatures, source/JSON formats, and the emitted CLI and posterior formats
remain unchanged.

## Invariants

- GraphSpec validation refuses unknown keys/endpoints, duplicate edges/CPTs,
  cycles, noncanonical rows, mismatched parent sets/order and invalid probability
  values. Row mass tolerance remains `1e-6`.
- Source authoring consumes the existing strict Bayes-net GNN subset, distinct
  from POMDP tensor blocks and the numbered pipeline workflow.
- Julia emission retains evidence observation interfaces, deterministic names
  and ordering. Printed marginals and sidecars use the original GraphSpec keys.
- Printed marginal parsing preserves insertion order and rejects duplicate or
  malformed values. Sidecar row-sum tolerance remains `1e-6 + n_states * 5e-7`,
  accounting for the emitter's six-digit rounding.
- `jev_factors` remains a reserved, shape-validated field preserved in JSON and
  ignored for inference. It establishes no additional factor semantics.

## Fixed-CPT inference

When the DAG's undirected graph is a forest, emission uses one factor per
CPT without seeding observation messages. Evidence at a child therefore
updates its ancestors. Otherwise it enumerates the joint states in
topological axis order, with the first axis slowest. A state's prior weight
is the product of the matching CPT entries, using each CPT's declared parent
order. Each deterministic observation matrix maps every joint state to its
original state on that axis. RxInfer conditions the prior on the observed
interfaces and predicts the unobserved ones. Because discrete messages can
floor structural zeros, projection retains only states allowed by both the
CPTs and the evidence and renormalizes the native posterior on that support.
No positive mass is discarded by a threshold. If a positive state disagrees
with its conditional mass by more than `1e-9` relative error, inference
stops instead of writing distorted marginals.

The joint path permits at most 65,536 joint states and 1,048,576 entries
across the dense observation matrices. It rejects oversized inputs before
allocating dense CPTs, evidence with zero or non-finite mass, and positive
products below the normal Float64 range. A product rounded down to zero
would otherwise discard a valid assignment.

`--learn` fits the separate Dirichlet model using mean-field variational
inference, not exact fixed-CPT conditioning. It retains the final iteration
for the sidecar. Only complete observations permit a Bethe free energy
score; with missing values RxInfer runs prediction instead.

## Dependency direction

The public facade imports these owners. `subset.py`, `julia_emitter.py` and
`marginals.py` consume `graphspec.py`; it imports no sibling owner. Each owner
is standard-library-only and performs no native execution during import.
