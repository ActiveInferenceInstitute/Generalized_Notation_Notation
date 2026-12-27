# Which policy filled the queue?

A one-tick delay changes what a sensor can tell us. The
[model](delayed_retry.gnn.md) starts with a known zero in memory.
The first tick reports that old command or returns a blank. Only the
second report contains information about the policy at the first tick.

## Reproduce the example

Use the repository environment at the checkout root. Run these commands
with the same interpreter throughout.

```sh
python -m gnn.cli validate --strict examples/observable_evidence/delayed_retry.gnn.md
python examples/observable_evidence/check.py > study.json
python -m unittest discover -s examples/observable_evidence
python examples/observable_evidence/render.py study.html
```

Open the generated HTML offline. The first two panels use the model and
the [exact test calculations](check.py). The third is a separate example
about motion. The example belongs outside the pipeline input corpus.

## Observation and decision

The policy draws a zero with probability 4/5 or 1/2. At each tick the
sensor reveals the old command with probability 1/4. Otherwise the
observer receives a blank. A visible zero and a blank are distinct
symbols. The columns of B index policies. To build the controlled
transition for replacement, repeat the chosen command distribution at
every old state. To hold a command, use an identity transition.

After discarding the first report, the laws under independent replacement
are (30, 8, 2)/40 and (30, 5, 5)/40 in blank, zero, one order. Maximize
the probability of accepting the candidate under its own law, allowing
at most 1/10 probability of accepting it under the comparator. The
[checker](check.py) groups comparator masses by likelihood ratio and
multiplies ratios for fresh independent draws. Accept the highest scores,
then randomize on the last tie to reach exactly 1/10. All decimals are
checked against the literal parameter text before rational arithmetic.

| Experiment | Optimal power |
| --- | --- |
| One fresh report | 4/25 |
| Four fresh readings of one held command | 4/25 |
| Four slots, unmarked random copies | 89621/480000 |
| Four slots, marked random copies | 482359/2560000 |
| Four independent draws | 72479/320000 |

In both random designs the first slot is fresh. At each later slot a
fair coin selects a fresh report or a copy of the preceding report.
When the flags are visible the decision uses a single budget over the
joint distribution of words and flags. When hidden, sum over the flags
under each policy before taking the ratio. For example, zero, zero,
zero, one with every slot fresh has ratio 1.6384. Copying the first
zero twice and then refreshing gives ratio 0.64 for the very same word.
They straddle the marked cutoff 1.6.

## What can a block count certify?

For independent blocks with correct marginals but arbitrary internal
dependence, picking one fixed entry per block is enough. Repeating a
single draw throughout each block is allowed, so no rule has a better
uniform guarantee. The 90% target needs 64 blocks. Power is about
89.6561% at 63 and 90.0358% at 64. More independent blocks cannot
reduce optimal power because the observer can discard later draws.
This statement depends on the experimental design. A file of 192
rows alone does not imply 64 blocks. Applying the 64-draw rule to
64 copies of a single draw produces 20% power at **12.5% false positives**.

If one fresh candidate law changes by at most d in total variation,
the same rule loses at most k d power over k independent draws. Change
one law at a time and average the decision over all other draws. The
result is still in [0, 1]. The comparator is held fixed in the slider.
A changed comparator needs its own size allowance.

## Motion panel

For equally likely positions +s² and −s², use a positive reading with
likelihood (1 + position)/2. At s = 1/2 the likelihoods are 5/8 and 3/8.
The first-order forecast around zero gives 1/2 for both. The second
derivative bound 2 and sensor slope 1/2 give error at most 1/8. Until
delivery there is no likelihood factor. After delivery the evidence
is 1/2, the posterior L¹ error is 1/4 and the conservative bound is
1/2. Including acceleration recovers the quadratic exactly. The one-step
regret illustration assumes the same continuation cost bounded by one
in both backups. These quantities are analytic illustrations.

## Evidence boundary

The JSON schema is scoped to this worked example. It contains the input
axes and laws, the first and fresh report laws, exact thresholds, tie
probabilities and power, and a deliberately misapplied rule. A separate
Ontology checker can reconstruct these values from controlled kernels
and count tables. Its vocabulary pin remains independent of this example.
These are finite known-law calculations. No empirical calibration or
inference of an unknown reward is assumed.
