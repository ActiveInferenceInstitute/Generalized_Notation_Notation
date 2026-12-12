# active_inference_power

**Repository**: [`ActiveInferenceInstitute/active_inference_power`](https://github.com/ActiveInferenceInstitute/active_inference_power)
· **Default branch**: `main` · **Checked** against origin `main` on 2026-12-11.

## What it models

A reproducible statistical-power simulation suite for adaptive studies with an
embedded active inference agent: multiple-testing corrections, sequential
e-processes, and action-loop operating characteristics, using real pymdp
inference. The GNN specifications carry the two agent models the simulations
run.

## GNN specification

- `models/reference_action_loop.gnn.md` — the reference action loop.
- `models/sequential_evidence_agent.gnn.md` — the sequential evidence agent.

## Pinned GNN revision

[Power at `72a20bd0`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/72a20bd0ebec6b1c422e36a897be1f8283dcf650/models/gnn-pin.json)
pins `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier observation.

Origin `main` at [`9a7502df`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/9a7502df16ecae7b856dd1fdcf0ca648d3b4e105/models/gnn-pin.json)
declares `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041` (observed 2026-12-06).

Earlier observation.

Origin `main` at [`934f93c3`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/934f93c33ef966ddd8f32c7c18393824348c2cf8/models/gnn-pin.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `models/gnn-pin.json`
(observed 2026-11-30).
[active_inference_power #38](https://github.com/ActiveInferenceInstitute/active_inference_power/pull/38) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`2aa8ded2`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/2aa8ded292ca7810631f0f5971387df2a866da7d/models/gnn-pin.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `models/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`2fb114e5`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/2fb114e59c7f8efacef75357e0bfb409b035c7b8/models/gnn-pin.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `models/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`e7e7ab76`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/e7e7ab76b6421c71af9e1e13df533f7829b1f62c/models/gnn-pin.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `models/gnn-pin.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`models/gnn-pin.json` records tag `v5.1.0` and commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`.

## Conformance and validation evidence

The [workflow job](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/72a20bd0ebec6b1c422e36a897be1f8283dcf650/.github/workflows/ci.yml#L58)
`gnn-conformance` checks out the pinned producer and runs `./run.sh gnn`.
[Power #43](https://github.com/ActiveInferenceInstitute/active_inference_power/issues/43)
tracks enabling the type checker once an eligible version is released.
[Power #34](https://github.com/ActiveInferenceInstitute/active_inference_power/pull/34)
retains the earlier local v5.3.0 results.

## An action can change the observation law

The [reference loop](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/72a20bd0ebec6b1c422e36a897be1f8283dcf650/models/reference_action_loop.gnn.md)
at `72a20bd0` declares `a_tensor_order: action_observation_state`. Its likelihood
has dimensions $6 \times 2 \times 8$. For each action and state, sum over
the two **outcomes**. At state zero the low-report probabilities for actions
zero and one are $4/5$ and $22/25$. Removing the action index loses this distinction.

For a zero-based state $s$, let $H=s \bmod 2$ and
$C=\lfloor s/2\rfloor \bmod 2$. Write $P=1$ for actions 1 and 3, and
$P=0$ for other actions. The probability of a low report in the file is

$$
L=H+(1-2H)\left(\frac45+\frac{C}{25}+\frac{2P}{25}\right).
$$

Suppose a joint law couples states and actions. Compare it to the product
of its own marginals. Every summand depending only on the state or only on
the action has the same mean. The single cross term gives

$$
\Pr_{\rm joint}(\mathrm{low})-\Pr_{\rm product}(\mathrm{low})
= -\frac{4}{25}\operatorname{Cov}(H,P).
$$

The high-report change has the opposite sign, so the absolute low-report
change equals total variation. Each indicator has variance at most $1/4$.
Cauchy–Schwarz bounds the change by **four percentage points**. With the
uniform state prior, the first two couplings below attain the bound.
All three use actions 0 and 1 equally often.

| Action as a function of state | Joint low | Independent low | Difference |
|---|---:|---:|---:|
| $1-H$ | $27/50$ | $1/2$ | $+1/25$ |
| $H$ | $23/50$ | $1/2$ | $-1/25$ |
| $C$ | $1/2$ | $1/2$ | $0$ |

The last coupling is dependent even though it preserves the report law.
These are mathematical examples. A policy need not observe the hidden state.

### Replay the table

Run the following Python 3.10+ code from the Power checkout at the revision
above. It reads decimal probabilities as exact fractions and checks every
column before averaging. The checks apply only to this fixture.

```python
import json
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path

raw = Path("models/reference_action_loop.gnn.md").read_bytes()
assert sha256(raw).hexdigest() == "5ba673dbfbed1cdeddf29d90c2801bf4953f7b5c0d069cf0caac57a549b3aed7"
body = raw.decode().split("\nA={", 1)[1].split("}", 1)[0]
a = json.loads("[" + body.replace("(", "[").replace(")", "]") + "]",
               parse_int=Q, parse_float=Q)
assert len(a) == 6 and all(len(block) == 2 for block in a)
states = range(8)
for u, (low, high) in enumerate(a):
    assert len(low) == len(high) == len(states)
    for s in states:
        h, c = s % 2, s // 2 % 2
        assert low[s] >= 0 and high[s] >= 0 and low[s] + high[s] == 1
        assert low[s] == h + (1 - 2*h)*Q(20 + c + 2*(u in (1, 3)), 25)

independent = sum(a[u][0][s] for s in states for u in (0, 1)) / 16
assert independent == Q(1, 2)
for choose, expected in [(lambda s: 1 - s%2, Q(27, 50)),
                         (lambda s: s%2, Q(23, 50)),
                         (lambda s: s//2%2, Q(1, 2))]:
    assert sum(choose(s) for s in states) == 4
    joint = sum(a[choose(s)][0][s] for s in states) / 8
    assert joint == expected
    print(joint, independent, joint - independent)
```

## Replay the producer check

Run these commands in the GNN development checkout with `POWER` pointing to the
Power checkout at `72a20bd0`. They exercise the contract in
[issue #597](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/issues/597).

```bash
model="$POWER/models/reference_action_loop.gnn.md"
uv run --frozen --no-sync python -m gnn.extract "$model" --strict-probabilities --compact
uv run --frozen --no-sync python -m gnn.model_record "$model" --compact
uv run --frozen --no-sync python -m pytest tests/extract/test_controlled_observations.py
```

The file declares `a_tensor_order: action_observation_state` in
`ModelParameters`. Extraction preserves the source order. Look for
`matrix_provenance.A.observation_axis` equal to 1, an empty
`extraction_errors` list in the model record, and a valid type check.
The regression reconstructs all 48 columns, checks each pure action, and
transports the mixture weights through all 720 permutations of the actions.

The flat POMDP and PyMDP likelihood adapters require a state-only observation
matrix. They report `unsupported-action-likelihood` for this declaration.
An explicitly selected slice describes a sensor at one fixed action. That
slice cannot describe a policy that changes the action as a function of state.
Power continues to use the released pin above.
