# PyMDP to GNN and back

Use the Institute fork's GNN interoperability guide. Its example exports one hidden-state factor and one observation modality. Check that the model's `B` tensor explicitly uses the order `next_state_previous_state_action`. Keep program and specification representations of the same time horizon.

```sh
uv sync --group test --extra gnn
PYMDP_GNN_CHECKOUT=/path/to/Generalized_Notation_Notation ./gate.sh gnn
```

Run these steps from the pinned PyMDP checkout after preparing an admitted GNN checkout that contains the bridge's locked parser revision. The gate covers pin and pointer checks, then the native round-trip test. Read the comparison receipt, including whether render and execute ran. The upstream test compares recorded beliefs for the same action/observation sequence within `1e-6`. A model outside the supported factor or modality scope belongs in a separately documented factored route. [PyMDP interoperability and test scope](https://github.com/ActiveInferenceInstitute/pymdp/blob/1c160ae37133c4002689d1334ff69696354995fd/docs-mkdocs/guides/gnn-interoperability.md)
