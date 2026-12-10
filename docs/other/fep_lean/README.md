# FEP_Formal bridge for GNN

GNN owns the model notation, parsing, rendering, and execution interfaces.
FEP_Formal owns the Lean definitions and proofs for the bridge's finite and
continuous linear-Gaussian model families. The shared [bridge contract
mirror](bridge-contract.md) records version 0.7 and the source-owner boundary.
The current sibling checkout is `../fep_formal`. The historical GNN directory
name `fep_lean` also appears in retained source-pin keys and proof records.

## Choose a task

| Task | Guide |
| --- | --- |
| Understand the interchange schema and model families | [Bridge contract mirror](bridge-contract.md) and [GNN syntax](../../gnn/gnn_syntax.md) |
| Find the currently qualified pair and available evidence | [FEP_Formal in the downstream registry](../../downstream/fep-formal.md) |
| Qualify a new pair or change a declared owner file | [Paired-revision procedure](../../development/fep_lean_paired_revision.md) |
| Compute the Bayes risk of merging finite sensor outcomes | [GNN model and exact decision counts](../../../examples/finite_decisions/README.md) |
| Compare fixed and adaptively purchased readings of the same hidden class | [Finite-horizon risk table](../../../examples/finite_decisions/README.md#what-happens-after-several-readings) and [worked stopping rule](../../../examples/finite_decisions/README.md#when-should-the-classifier-stop-buying-readings) |
| Use GNN's execution-only Lean adapter | [Execution guide](../../execution/README.md) and [Lean runner source](../../../src/gnn/execute/lean/lean_runner.py) |

## Check source custody

From an installed FEP_Formal checkout for the intended source pair, give the
bridge the explicit GNN repository root. Substitute your checkout path below.

```bash
uv run --frozen --no-sync fep-formal bridge status --gnn-root /path/to/gnn
```

The read-only command checks the bound source owners and retained finite and
continuous emissions. Use the [downstream record](../../downstream/fep-formal.md)
for the exact GNN v5.4.0 partner. To inspect the maintained FEP_Formal program
from that repository's current docs, start at
`../fep_formal/docs/integrations/README.md` and follow its GNN bridge route.

## Read the evidence by scope

The v5.4.0 reciprocal pair includes the Q7 scalar continuous coefficient proof.
FEP_Formal later added `FactorizedConforms` and a two-factor discrete exemplar
under `FEP.GnnFactorized`. That foundation states when lawful component tables
give a lawful joint discrete payload. The [downstream record](../../downstream/fep-formal.md#factorized-lean-foundation)
links the separate proof revision and its acceptance scope.
Step 12's `lean` runner invokes the bridge's `verify-document` operation for a
selected document and records a receipt for that operation.

The [catalogue snapshot](fep_lean.md) and [collaboration program](fep_lean_gnn.md)
retain the earlier architecture and commands. [Maintenance guide](AGENTS.md)
