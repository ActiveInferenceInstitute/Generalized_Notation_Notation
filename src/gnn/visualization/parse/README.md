# Visualization Parse

GNN file parsing utilities tailored for the visualization pipeline.

## Exports

- `GNNParser` — Configurable parser for extracting visualization-ready data from GNN files,
  including state spaces, connection graphs, and matrix specifications
- `parse_gnn_content()` — Parse raw GNN markdown content into structured sections

## Dependencies

The fallback uses the GNN line grammar, the shared matrix literal reader and the visualization matrix helpers. The preferred input is the structured Step 3 model.

## Usage

```python
from gnn.visualization.parse import GNNParser, parse_gnn_content

parser = GNNParser()
model = parser.parse_file(gnn_file_path)
```


## Which value to use

Use the `value` of an item in `parameters` when row and column identity
matters. A compatible `row[1,2,type=float]` declaration makes
`row=[0.2,0.8]` a single row, `[[0.2,0.8]]`. A declaration of shape `[2]`
keeps the same entries in a vector. The flat `matrices` sample is for
display and cannot recover the original axes. Conflicting extents need
validation before use. See the
[reader comparison](../../../../tests/gnn/test_matrix_literal.py).

A bare identifier such as `message_passing=clustered_mean_field` is a
text setting. The reader keeps it in `parameters` and excludes it from
`matrices`. This fallback applies to a single option name outside an
array. It does not evaluate expressions or admit names as numeric entries.
