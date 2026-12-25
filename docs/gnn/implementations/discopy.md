# DisCoPy implementation backend

DisCoPy is a Python library for string diagrams. GNN uses it to draw the
wiring of a model. The generated program contains one box for each entry in the
`Connections` section and saves the result as JSON. It calculates no beliefs,
actions or scores.

Upstream references: [DisCoPy documentation](https://docs.discopy.org/) and
[DisCoPy: Monoidal Categories in Python](https://doi.org/10.4204/EPTCS.333.13).

## Run it

DisCoPy is a core dependency, so no extra is needed.

```bash
uv run --frozen --no-sync python src/gnn/main.py --only-steps "3,11,12" \
  --frameworks discopy --target-dir input/gnn_files/pomdp_gridworld \
  --output-dir output/discopy_check
```

## From connections to boxes

Each connection becomes one `Box`. Its input wires are the variables on the left
of the relation and its output wires are the variables on the right. A group such
as `(s,u)>s_prime` gives a box with two input wires.

| Relation | Label in the box name | Example | Box name |
|---|---|---|---|
| `>` or `->` | `generates` | `D>s` | `D__generates__s` |
| `-` | `couples` | `s-A` | `s__couples__A` |
| `=` | `defines` | `q=s` | `q__defines__s` |

`build_diagram()` joins the boxes in the order of the file. It uses sequential
composition (`>>`) when the outputs so far are exactly the inputs of the next box,
and places the boxes side by side (`@`) otherwise. It does not copy or merge
wires, and it adds no component that the file does not declare. The order of the
connections can therefore change the shape of the diagram without changing the
list of boxes.

The renderer reads the size of each variable and the `num_*` model parameters and
stores them beside the diagram. It does not put matrix values into the boxes.

## What it refuses

| Case | Result |
|---|---|
| No `Connections` entries | `unsupported-discopy-connections`. The renderer does not substitute a generic Active Inference circuit. |
| A connection with an empty side or an unknown relation | `unsupported-discopy-connections`, with the number of the entry |
| Continuous models and models with a named execution contract, such as switching dynamics | `unsupported`, with the reason |

Step 11 records a refusal in `render_processing_summary.json`. Step 12 does not
run a refused model.

## Output

The program writes two files to `discopy_diagrams/`.

- `circuit_analysis.json` holds `num_connections`, `num_boxes`, `box_names`,
  `diagram_domain`, `diagram_codomain`, the declared connections and the
  signature of each box.
- `circuit_info.json` adds the model name, the time of the run, the variables with
  their sizes and the permutation metadata.

`num_boxes` equals `num_connections` for every accepted model. For
[two_state_bistable.md](../../../input/gnn_files/discrete/two_state_bistable.md)
both are 11. DisCoPy has no entries in the belief, action and score columns of the
cross-framework report, because it produces none.

Matrix permutations passed through the `matrix_permutations` option are checked
and recorded. They are not applied to the diagram, and the output says so in
`matrix_permutation_applied_to_diagram`.

## Source

| Stage | Module | Entry point |
|---|---|---|
| Rendering | [discopy_renderer.py](../../../src/gnn/render/discopy/discopy_renderer.py) | `render_gnn_to_discopy()` |
| Execution | [discopy_executor.py](../../../src/gnn/execute/discopy/discopy_executor.py) | `execute_discopy_script()` |
| Analysis | [analyzer.py](../../../src/gnn/analysis/discopy/analyzer.py) | `generate_analysis_from_logs()` |

The renderer folder also holds a separate translator that evaluates diagrams as
arrays. Its limits are in the
[renderer notes](../../../src/gnn/render/discopy/README.md).

## See also

- [Backend index](README.md)
- [Framework integration guide](../integration/framework_integration_guide.md)
- [CatColab](catcolab.md), a manual hand-off to another categorical tool
