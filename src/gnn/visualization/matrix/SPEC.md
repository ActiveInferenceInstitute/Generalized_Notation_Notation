# Matrix Visualization — Technical Specification

**Version**: [pyproject.toml](../../../../pyproject.toml) (canonical)

## Supported Matrix Types

- 2-D likelihood matrices (`A`)
- 2-D passive/single-action transition matrices (`B`)
- 3-D transition tensors with an explicit transition type or canonical B name
- Generic 3-D tensors shown as axis-index slices without transition/action claims
- Prior distributions (D vectors)

## Discrete model layout

`discrete_matrix_layout` and `plot_discrete_matrices` accept the following
subset of arrays. Shared axes must have the same length.

| Key | Ordered axes | Meaning |
| --- | --- | --- |
| A | observation, state or action, observation, state | Observation probabilities for each state and optional action |
| B | next_state, state or next_state, state, action | Next-state probabilities for each current state and optional action |
| C | observation, outcome or next_state | Preference logits or probabilities |
| D | state | Initial distribution |
| E | action | One-step action prior |
| F | outcome, next_state | Terminal outcome probabilities for each next state |

The default C axis is `outcome` when F is present and `observation` otherwise.
Specify `preference_axis` to override it. Probability vectors and each
conditional distribution must have entries in [0, 1] and sum to one within
the extraction tolerance (absolute 1e-6). All arrays require finite real
numbers up to 64 bits. Inputs keep their original orientation and scale.
Use one nonempty, unique label per index on any named axis. Equally sized
next and current states share supplied state names unless overridden.
Other unnamed indices receive zero-based numeric strings.

The `gnn.discrete_matrix_layout.v1` dictionary contains `axes` (ordered
labels by axis), `matrix_axes` (original axis order by key), `missing`
(absent or null keys), `preference_axis`, `preference_space` and `panels`.
Panels follow A through F, then increasing action index within each key.
Each includes `matrix`, `role`, `unit`, `axes`, `values` and `action`. Matrix
axes are row then column. Vectors retain one axis. An explicit action
axis on A or B yields one plane per index, including singleton actions.
Other panels carry a null action. The plot requires at least one panel
and rejects figures above the shared height limit. Heatmaps share the
[0, 1] scale, with numeric annotations up to 25 cells and a colour bar
for larger planes. Values in the exported layout retain full precision.

## Heatmap Configuration

- Colormap: `viridis` (default), configurable
- Annotations: cell values shown when matrix ≤ 10×10
- Statistical sidebar: mean, std, min, max per row/column
- Correlation heatmaps of at most 100 cells use explicit symmetric limits
  `[-max(abs(values)), max(abs(values))]` so zero retains the palette center
  without older upstream colormap mutation. All-zero values use a unit
  color domain solely for plotting. Correlation computation, constant-column
  zero substitution, annotations, labels, and the larger image branch retain
  their existing behavior.

## 3D Tensor Handling

Transition tensors use per-action slices. Generic tensors use explicit zero-based
axis identities, tensor-wide statistics and shared original-value limits.
Unspecified units remain explicit; signed values are preserved.
For POMDP transition tensors, `B` shape is `(next_state, previous_state,
action)`. Stochastic validation sums over `next_state` for each
`previous_state`/`action` column. Every action slice is exported to CSV.

## Output Formats

- PNG (native matrix artifacts, 300 DPI)
- Matplotlib formats selected by the Python caller's output filename; the
  pipeline does not expose a separate SVG command-line option
- CSV (always, alongside visual output)
