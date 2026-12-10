# What does merging sensor reports cost?

A classifier guesses one of two equally likely hidden classes. Its sensor
returns one of three outcomes. The reporting device merges the first two
outcomes, so a classifier reading its output must make the same guess for
both. The [GNN model](observation_reports.gnn.md) specifies the class prior
`D`, sensor likelihood `A[outcome,class]` and reporting channel
`K[report,outcome]`. Each column of `A` and `K` sums to one.

| Information available | Joint counts by class, one row per visible outcome | Optimal class guesses | Errors per 16 decisions |
| --- | --- | --- | --- |
| Original sensor outcome | (6, 1), (2, 3), (0, 4) | 0, 1, 1 | 3 |
| Merged report | (8, 4), (0, 4) | 0, 1 | 4 |
| Single constant report | (8, 8) | Either class | 8 |

These are exact masses on a scale of 16. Multiplying each likelihood
column by its class prior gives the fine joint table. Left multiplication by
`K` adds the first two rows. The resulting report favors class 0, so the
second sensor outcome loses its class-1 guess. Under zero-one loss this
raises Bayes risk by 1/16. Erasing every outcome raises it by a further 1/4.

From the GNN checkout, run these commands in its installed environment.

```bash
uv run --frozen --no-sync gnn validate examples/finite_decisions/observation_reports.gnn.md --strict
uv run --frozen --no-sync python examples/finite_decisions/check.py
uv run --frozen --no-sync python -m doctest examples/finite_decisions/check.py
```

The checker reads the model with GNN's structured parser, computes both
matrix products with rational arithmetic, and counts the errors of a best
guess for each visible outcome. The general inequality for a Markov
postprocessor is stated in FEP_Formal at the linked source revision.
[Lean theorem `bayesRisk_mono_under_observationGarbling`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a8779452031695387a158646b7854f6bd70e7cf/lean/FepSketches/decision_risk.lean#L346-L355)
