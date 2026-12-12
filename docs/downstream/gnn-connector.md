# GNN Connector and the two-action bandit

The public [bandit model](https://github.com/ActiveInferenceInstitute/gnn-connector/blob/a7c3602ae0ef124a9cd71c04d8b4678e56bb89d3/examples/models/two_armed_bandit.gnn.md)
has six states. The context selects which arm pays more often. The second
state component records the initial position or the last arm played.
The likelihood has three outcomes, in order, no observation, loss and win.
The transition array is indexed by next state, previous state and action.

## Check the first observation by hand

The prior places equal mass on the two starting states. Choosing the left
arm moves this mass to the two left-arm states without changing the context.
The win probabilities there are 4/5 and 1/5. The marginal win probability
is therefore 1/2 and Bayes' rule gives a left-context posterior of
`(4/5 × 1/2) / (1/2) = 4/5` after a win.

| Action | Outcome | Outcome probability | Posterior probability of left context |
| --- | --- | ---: | ---: |
| Left | Win | 1/2 | 4/5 |
| Left | Loss | 1/2 | 1/5 |
| Right | Win | 1/2 | 1/5 |
| Right | Loss | 1/2 | 4/5 |

Neither action puts mass on the no-observation outcome after this transition.
Both actions give the same expected information about the context on the
first trial. In natural units the posterior divergence from the prior is

```text
(4/5) log(8/5) + (1/5) log(2/5) = 0.1927447570 nats.
```

The equality follows because swapping the arm or outcome swaps the two
posterior weights and the prior is symmetric. This calculation checks axis
order and the first update. It does not establish an optimal eight-step policy
or the fidelity of any exported representation.

## Reproduce the reader check

The [pin](https://github.com/ActiveInferenceInstitute/gnn-connector/blob/a7c3602ae0ef124a9cd71c04d8b4678e56bb89d3/.github/gnn-pin.json) binds one model to GNN v6.0.0 at
`574a43ed25670d52e1e6c0a8418ab25cb2f47041`. Follow the [reader guide](https://github.com/ActiveInferenceInstitute/gnn-connector/blob/a7c3602ae0ef124a9cd71c04d8b4678e56bb89d3/.github/GNN.md)
to prepare the separate environment. The [local command](https://github.com/ActiveInferenceInstitute/gnn-connector/blob/a7c3602ae0ef124a9cd71c04d8b4678e56bb89d3/run.sh) invokes
the [reader check](https://github.com/ActiveInferenceInstitute/gnn-connector/blob/a7c3602ae0ef124a9cd71c04d8b4678e56bb89d3/scripts/check_gnn_reader.py). It verifies the installed
revision before checking the pointer and model. No hosted GNN job is claimed.

From the connector root with that interpreter active, run

```sh
python -m gnn.importers check --repo . --require-pointer --typecheck
```

On 2026-12-12 this command accepted the public revision `a7c3602` with
one specification. The probability calculation above uses the model's own
arrays and is independent of the importer verdict.

[Back to the downstream registry](README.md)
