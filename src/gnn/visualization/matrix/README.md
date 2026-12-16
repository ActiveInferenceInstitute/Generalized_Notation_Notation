# Matrix Visualization

Heatmap and statistical visualization for model likelihood, transition,
preference, prior, and PyMDP/POMDP tensor matrices.

## Files

- `visualizer.py` — Matrix heatmap engine with 3-D tensor support. POMDP `B`
  and explicitly indexed `B_fN` tensors use `(next_state, previous_state, action)` and validate stochasticity
  by summing over the next-state axis for each previous-state/action column.
- `layout.py` — Named, ordered panels and a composite discrete model figure
- `extract.py` — Matrix extraction from parsed models
- `compat.py` — Shared helper exports

## Inspect one discrete model

Use `discrete_matrix_layout` to inspect every supplied value in a JSON-ready
dictionary. Use `plot_discrete_matrices` to compare the same panels in a
Matplotlib figure. Each control has its own transition plane. For this
switch, averaging the two planes would hide both deterministic actions.

```python
import json
from pathlib import Path

import numpy as np
from gnn.visualization import discrete_matrix_layout, plot_discrete_matrices

matrices = {
    "A": [[0.9, 0.2], [0.1, 0.8]],
    "B": np.stack([np.eye(2), np.fliplr(np.eye(2))], axis=-1),
    "C": [-1, 2],
    "D": [0.5, 0.5],
    "E": [0.4, 0.6],
}
labels = {
    "state": ["off", "on"],
    "observation": ["dim", "bright"],
    "action": ["hold", "switch"],
}

layout = discrete_matrix_layout(matrices, labels=labels)
assert layout["missing"] == ["F"]
assert layout["panels"][2]["values"] == [[0, 1], [1, 0]]
Path("switch.json").write_text(json.dumps(layout, indent=2), encoding="utf-8")
figure = plot_discrete_matrices(matrices, labels=labels, title="Switch")
figure.savefig("switch.png", dpi=160)
```

For a parsed GNN model, start with `collect_visualization_matrices(parsed)`
from `gnn.visualization` to resolve the stored order of B. Select the
supported matrices for one discrete model explicitly. The layout accepts
canonical data and rejects unknown keys. A single action prior E represents
a choice among actions at one step. A prior over longer policies needs a
separate policy axis and cannot be passed as E here.

For a terminal outcome model, include `F[outcome, next_state]` and supply
preferences over outcomes. For preferences directly over next states,
pass `preference_axis="next_state"`. The default C contains logits. Use
`preference_space="probabilities"` when C already contains probabilities.
See the [axis and panel contract](SPEC.md#discrete-model-layout) for
dimensions and validation.

## Outputs

- Pipeline PNG visualizations; direct Python filename/Matplotlib options control other formats.
- Canonical `B`/`B_fN` action planes; other 3-D tensors retain explicit generic axis slices unless the direct caller declares `tensor_type="transition"`. Generic tensors do not receive POMDP transition diagnostics.
- Independent, source-labeled CSV exports for every matrix and every 3-D axis-2 plane, using bounded disambiguated filenames so one matrix cannot overwrite another.
- POMDP transition analysis panels for entropy, stochasticity, and dominant
  next-state structure. Natural-log entropy is in nats with the exact `0*log(0)=0` limit; invalid probabilities receive an unavailable reason.
- Color-normalized black/white annotations preserve signed values. Heatmap axis bases and caller-declared units are explicit; undeclared units remain unspecified.
- Small correlation heatmaps retain their actual column-correlation values,
  annotations, and index labels with a symmetric signed colorbar around zero.
  Explicit color limits avoid upstream older colormap mutation. When the
  existing constant-column handling yields only zeros, the `[-1, 1]` color
  domain is a display fallback; it adds no inferred correlations or numeric
  data. The existing one-row/one-column data passthrough and large-matrix image
  branch remain unchanged.

## See Also

- [Parent: visualization/README.md](../README.md)
