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

## When is the second reading informative?

Keep the class fixed for both readings. A fresh draw uses the same sensor
likelihood independently conditional on the class. For class `s` and
ordered outcomes `i,j`, its joint probability is
`D[s] A[i,s] A[j,s]`. A device that copies the first reading has joint
probability `D[s] A[i,s]` on `i=j` and zero elsewhere. Summing over the
second outcome gives the original single-reading table in both cases.

The following entries are class-0 and class-1 joint counts per 128
decisions when both readings are fresh. Summing the smaller count in
each cell gives 11 errors. For instance, reading 1 alone favors class 1,
but the pair (1,0) favors class 0 by twelve cases to three.

| First reading | Second 0 | Second 1 | Second 2 |
| --- | ---: | ---: | ---: |
| 0 | (36, 1) | (12, 3) | (0, 4) |
| 1 | (12, 3) | (4, 9) | (0, 12) |
| 2 | (0, 4) | (0, 12) | (0, 16) |

A copied reading only places the original counts on the diagonal. Its
optimal error stays at **3/16**, or 24/128. With a fresh draw the error is
**11/128**, a reduction of 13/128. The distinction comes from the joint
law conditional on a shared class. Both experiments use the same prior
and the same likelihood for each individual reading.

## Reproduce the calculations

From the GNN checkout, run these commands in its installed environment.

```bash
uv run --frozen --no-sync gnn validate examples/finite_decisions/observation_reports.gnn.md --strict
uv run --frozen --no-sync python examples/finite_decisions/check.py
uv run --frozen --no-sync python -m doctest examples/finite_decisions/check.py
uv run --frozen --no-sync pytest tests/gnn/test_repeated_decision_example.py -q
```

The checker reads the model with GNN's structured parser, computes both
matrix products with rational arithmetic, and counts the errors of a best
guess for each visible outcome. The general inequality for a Markov
postprocessor is stated in FEP_Formal at the linked source revision.
[Lean theorem `bayesRisk_mono_under_observationGarbling`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a8779452031695387a158646b7854f6bd70e7cf/lean/FepSketches/decision_risk.lean#L346-L355)
