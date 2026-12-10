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

## What happens after several readings?

With $n$ fresh draws, the observation history has $3^n$ possible ordered
outcomes. For a fixed hidden class, every ordering with counts
$(c_0,c_1,c_2)$ has the same likelihood. There are
$n!/(c_0!c_1!c_2!)$ such orderings. Multiply each class prior by
$\prod_i A[i,s]^{c_i}$, subtract the largest joint mass from the sum over
classes, and multiply the result by the number of orderings. Summing these
errors needs only $(n+1)(n+2)/2$ count vectors. At eight readings this is
45 rows for 6,561 ordered outcomes.

| Readings | Fresh sensor readings | Fresh readings, each merged | First reading copied |
| ---: | ---: | ---: | ---: |
| 0 | 1/2 | 1/2 | 1/2 |
| 1 | 3/16 | 1/4 | 3/16 |
| 2 | 11/128 | 1/8 | 3/16 |
| 3 | 45/1024 | 1/16 | 3/16 |
| 4 | 191/8192 | 1/32 | 3/16 |
| 8 | 47879/33554432 | 1/512 | 3/16 |

![Exact error for zero through eight readings. Independent fine readings give the lowest error. Fresh merged reports halve their error with each observation. Copies retain error 3/16 after the first reading.](repeated-risk.svg)

The merged sensor provides an independent check. Class 0 always emits
merged report 0. Class 1 emits it half the time. The optimal rule guesses
class 1 exactly when report 1 appears. Its only errors are class-1 cases
with $n$ zeros, giving risk $2^{-(n+1)}$, including a permissible tie-break
at $n=0$. Copying a single fine reading preserves its first decision at
every positive horizon.

## Reproduce the calculations

From the GNN checkout, run these commands in its installed environment.

```bash
uv run --frozen --no-sync gnn validate examples/finite_decisions/observation_reports.gnn.md --strict
uv run --frozen --no-sync python examples/finite_decisions/check.py
uv run --frozen --no-sync python examples/finite_decisions/check.py --rounds 8
uv run --frozen --no-sync python -m doctest examples/finite_decisions/check.py
uv run --frozen --no-sync pytest tests/gnn/test_repeated_decision_example.py -q
uv run --frozen --no-sync python examples/finite_decisions/render_horizons.py examples/finite_decisions/repeated-risk.svg
```

The checker reads the model with GNN's structured parser, computes both
matrix products with rational arithmetic, and counts the errors of a best
guess for each visible outcome. The general inequality for a Markov
postprocessor is stated in FEP_Formal at the linked source revision.
[Lean theorem `bayesRisk_mono_under_observationGarbling`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a8779452031695387a158646b7854f6bd70e7cf/lean/FepSketches/decision_risk.lean#L346-L355)
