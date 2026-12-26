# Three finite energy calculations for one meter

A meter emits three possible readings from two hidden states. Given the same observation, an agent can ask how well its trial belief fits, which action to choose next, or how to score a joint choice of policies and future beliefs. Each question has a separate function in [gnn.analysis](../../../src/gnn/analysis/finite_energy.py). All three return costs in nats. Lower is better.

## Which reading was observed?

The [controlled instrument](https://github.com/ActiveInferenceInstitute/gnn-models/blob/e5e1e627843b9c5ebeb492c18e8912b0a99c78bc/src/gnn_models/data/controlled/controlled_observation.gnn.md) has likelihood A[reading, state] and transitions B[next state, previous state, action]. Columns sum to one, separately for every action. Its first reading occurs before any action.

```python
import numpy as np
from gnn.analysis import generalized_free_energy, observed_vfe, one_step_efe

A = np.array([[.6, .1], [.3, .2], [.1, .7]])
B = np.array([[[.9, .2], [.4, .7]], [[.1, .8], [.6, .3]]])
p = np.array([1/4, 3/4])
q = np.array([2/3, 1/3])
print([observed_vfe(o, q, p, A) for o in (0, 2)])
```

For one observed index $o$, variational free energy is

$$
F_o(q)=D_{\mathrm{KL}}(q\Vert p)-\sum_s q_s\log A_{os}.
$$

Holding the trial fixed gives **1.491655** for reading 0 and **2.037524** for reading 2. Reading 0 has probability $9/40$ and posterior $q$, so its value is exactly the surprisal. The alternative first reading 2 gives a different posterior. Its value includes a positive KL penalty.

## Which action should follow reading 0?

One-step expected free energy uses the predicted state law $r_u=B_u q$ and observation law $y_u=A r_u$. Supply normalized observation preferences $c$ with `preferences=` or supply finite logits with `preference_logits=`. The latter are normalized with a log softmax.

$$
G(r_u)=D_{\mathrm{KL}}(y_u\Vert c)+\sum_s r_u(s)H(A_{\cdot s})
      =-\sum_o y_u(o)\log c_o-I_{r_u A}(S;O).
$$

```python
c = np.full(3, 1/3)
costs = [one_step_efe(q, A, B, u, preferences=c) for u in range(2)]
print(costs)
print(one_step_efe(q, A, B, 1, preference_logits=[0, 0, 0]))
```

| Action | Predicted probability of state zero | Strict cost | Historical approximation |
| --- | ---: | ---: | ---: |
| 0 | 11/15 | 0.910489 | 1.678527 |
| 1 | 11/30 | 0.884991 | 1.755770 |

Neutral preferences make cross-entropy constant. More mutual information makes **action 1** preferable. The [historical helpers](../../../src/gnn/analysis/math_utils.py) retain earlier numerical behavior. `compute_expected_free_energy` adds predicted state entropy to preference cross-entropy, favoring action 0 here. `compute_variational_free_energy` aggregates all readings, giving 4.484731 in both trials. Use the strict functions explicitly for new finite calculations. Existing pipeline outputs have not been migrated.

## What is a report worth before choosing an action?

Suppose a switch can keep or flip a fair bit. We prefer the final bit to be zero.
A perfect meter lets us keep zero and flip one. How much does this help?

```python
import numpy as np
from gnn.analysis import evaluate_sensing

meter = np.eye(2)
switch = np.stack([np.eye(2), np.eye(2)[::-1]], axis=2)
result = evaluate_sensing(meter, switch, [0.5, 0.5], [1, 0])
print(result.preference.actions)  # [0 1]
print(result.mutual_information, result.preference.gain, result.efe.gain)
```

| Cost in nats | Best fixed action | Best action after reading | Gain |
| --- | ---: | ---: | ---: |
| Terminal preference surprisal | 0.813262 | 0.313262 | 0.500000 |
| Terminal expected free energy | 0.120115 | 0.313262 | −0.193147 |

The report supplies $\log 2$ nats about the **initial** bit. With a fixed action,
the terminal readout still reveals $\log 2$ nats about the **final** bit.
After conditioning on the perfect meter and choosing the action, the final bit
is certain. The terminal information term drops to zero. This explains the
negative EFE gain. The initial information is reported separately and never
subtracted a second time.

Use `evaluate_sensing(A, B, D, C, *, F=None, habits=None, precision=1.0)`.
The joint law at a fixed action $u$ is

$$
p_u(s,r,n,o)=D_s A_{rs} B_{nsu} F_{on}.
$$

Supply `D[state]`, `A[report, state]`, `B[next, state, action]` and
`F[outcome, next]` as probability laws summing to one on axis zero. The
numbers of initial and next states can differ. Omitting `F` reads out the
next state exactly. Supply finite logits `C[outcome]` for the terminal
preferences $c=\operatorname{softmax}(C)$. For an existing strictly positive
preference distribution, pass its natural logarithm.

The result contains `evidence[report]`, `posterior[report, state]` and
`mutual_information` $I(S;R)$. The two objectives are expected $-\log c_O$
(`preference`) and this same cost less $I(N;O)$ (`efe`). For each objective,
`fixed_costs[action]` uses the prior and `conditional_costs[report, action]`
uses the corresponding posterior. Recompute the terminal information under
each of those laws. In general, averaging conditional EFE at one action gives
a different value than evaluating EFE at the prior.

- `fixed` is the minimum prior cost and `fixed_action` is its index.
- `observed` averages the row minima weighted by predictive evidence.
  `actions[report]` gives the minimizing action for each reachable report.
  Exact ties in computed cost differences choose the lowest zero-based index.
- `gain` is `fixed - observed`. These are optimal costs before any charge for sensing.
- `action_posterior[report, action]` gives a separate soft choice proportional to
  $h_u\exp(-\gamma G_{ru})$, where $G$ is conditional terminal EFE,
  $h$ is the normalized `habits[action]` vector (uniform by default) and
  $\gamma$ is nonnegative finite `precision`. Zero habits exclude actions from
  this posterior only. At zero precision each reachable row reproduces the habits.
- A report with zero evidence has zero rows in both posteriors and both cost
  matrices. Its action index is $-1$. Filter on positive evidence before indexing.

### When a common cost hides the value of a report

A large shared preference cost can make distinct EFE values round to the
same float. Compare the terminal laws before adding the information terms.
For each belief and any reference action $v$, use
$\Delta L_u=\sum_o [p(o\mid u)-p(o\mid v)](-\log c_o)$.
The common offset cancels. Rank preferences by $\Delta L_u$ and EFE by
$\Delta L_u-I_u$, with $I_u=I(N;O)$ under that belief and action.
The soft choice uses a reference action with positive habit.

Rounding individual products or equal-cost group masses can hide a real
difference or invent a preference. The implementation expresses each
finite binary64 input at a shared power-of-two denominator per tensor.
It multiplies and sums the scaled integers through the terminal channel,
transition and conditional state weights. It rounds the preference
differences after subtracting a row minimum and dividing by the exact
conditioning mass. This keeps information terms and absolute display
costs in floating point. It gives no extra precision to the input model.

Let $a$ be the best fixed EFE action and $b_r$ the best action for report
$r$. By total expectation the prior preference cost of $a$ equals the
average of its conditional costs. Thus the gain can be evaluated as

$$
\sum_r p(r)\left[\Delta L_{ra}-\Delta L_{r b_r}+I_{r b_r}\right]-I_a .
$$

The preference gain uses its own minimizing actions and omits both
information terms. Both gains retain differences that can disappear when
subtracting rounded absolute costs. A policy that reuses $a$ on every
report has gain $-I(R;O\mid a)$ by the chain rule for the fixed-action
law $R\to S\to N\to O$. The optimal EFE gain is therefore at least
$-I(S;R)$. The preference gain is nonnegative.

The comparison uses NumPy and Python integers. With $s$ initial states,
$n$ next states, $m$ outcomes, $r$ reports and $u$ actions, the extra
preference calculation takes $O(mn+nsu+(r+1)su)$ integer operations.
It projects the loss vector through the channels once. The $mn$ term
vanishes for the implicit readout. The largest intermediate arrays
hold the scaled inputs, state/action losses and report/action costs.
Integer widths depend on the binary exponents of the supplied numbers.
The implementation does not enumerate contingent plans.

The [sensing tests](../../../tests/analysis/test_sensing.py) enumerate all paths
and all contingent action plans for a noisy meter and a distinct terminal channel.

## How can two uninformative reports carry information together?

Let $X$ be a fair hidden bit and $Y$ an independent fair draw. The second report is $Z=X \oplus Y \oplus N$ with independent flip probability $e=P(N=1)$. Either report in isolation is fair at every state. The pair recovers $X$ through a binary symmetric channel. The ordered rows below correspond to 00, 01, 10 and 11.

```python
from gnn.analysis import one_step_efe_components

e = 0.25
pair = np.array([[1-e, e], [e, 1-e], [e, 1-e], [1-e, e]]) / 2
hold = np.eye(2)[:, :, None]
parts = one_step_efe_components([.5, .5], pair, hold, 0, preferences=[.25] * 4)
print(parts.risk, parts.ambiguity, parts.total)
print(parts.preference_surprisal, parts.mutual_information)
```

The predictive pair stays uniform. Under uniform preferences the risk stays zero. Write $h(e)$ for binary entropy in nats. Conditional entropy is $\log 2 + h(e)$, and the information is $\log 2 - h(e)$. The implementation computes information directly by averaging channel-column divergences against the predicted observation distribution. It never recovers it by subtracting two large preference costs.

| Flip probability | Risk | Ambiguity | Preference surprisal | Information | Total EFE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.693147 | 1.386294 | 0.693147 | 0.693147 |
| 1/4 | 0 | 1.255482 | 1.386294 | 0.130812 | 1.255482 |
| 1/2 | 0 | 1.386294 | 1.386294 | 0 | 1.386294 |

### When can preference constraints change the ranking?

Keep the separate preferences fair. Their two one-step costs sum to $\log 4$. Let each joint preference be between $1/(4U)$ and $U/4$. At $U=1.9$ and $e=1/4$, compare two admissible choices.

```python
width = 1.9
low = 1 / width
fixed = np.array([low, 2-low, 2-low, low]) / 4
free = np.array([low, low, width, 4-2*low-width]) / 4
for c_pair in (fixed, free):
    joint = one_step_efe_components([.5, .5], pair, hold, 0, preferences=c_pair)
    print(np.log(4) - joint.total)
```

The first example preserves both fair margins and gives a positive gap. The second allows the margins to move and gives a negative gap. Only the preferences changed. These two examples demonstrate possible rankings. The [numerical tests](../../../tests/analysis/test_efe_components.py) also check all 129 flip probabilities $i/128$ under uniform preferences. The [formal study](https://github.com/ActiveInferenceInstitute/fep_formal/issues/376) considers extrema across whole preference families. The floating-point examples alone cannot establish those extrema or distinguish exact ties near a threshold.

### Can a displayed zero establish a tie?

Close to a threshold, subtracting two rounded costs can return zero or reverse a strict ranking. Start from the **rational model inputs** to decide the sign. A rational approximation of an already rounded result answers a different question.

For a flip probability $e$ and joint preference ratios $x_i=4c_i$, the gap above is the sum of $\log 2$, $e\log e$, $(1-e)\log(1-e)$ and $\frac14\sum_i\log x_i$. The following input lies just below the first fixed-margin tie at this noise level.

```python
from fractions import Fraction as F
from gnn.analysis import exact_log_sign

e = F(17, 64)
width = F(513672642067243, 281474976710656)
low = 1 / width
ratios = [low, 2-low, 2-low, low]
gap = [(1, 2), (e, e), (1-e, 1-e)] + [(F(1, 4), x) for x in ratios]
assert exact_log_sign(gap) == 1
assert exact_log_sign([(1, 4), (-2, 2)]) == 0
```

The [exact comparator](../../../src/gnn/analysis/log_contrast.py) accepts an iterable of (coefficient, argument) pairs of Python integers and fractions. It returns $-1$, $0$ or $1$ according to the sign of the sum. The empty sum and $0\log 0$ contribute zero. A negative argument or a nonzero coefficient at zero raises `ValueError`. A float or Boolean raises `TypeError`. Validate probability laws and the intended comparison separately. The comparator only decides the expression supplied.

To bound work it accepts at most 1,024 pairs and at most 4,096 bits per input numerator, denominator or running common denominator. It combines like arguments and divides integer exponents by their greatest common divisor. The sum of the reduced absolute exponents times the combined bit lengths of the corresponding numerator and denominator must be at most 1,048,576. An `OverflowError` leaves the sign undecided. The [tests](../../../tests/analysis/test_log_contrast.py) exercise both signs, exact cancellation and each refusal.

## Which policy and future belief are being evaluated?

This [finite convention](https://github.com/ActiveInferenceInstitute/fep_formal/blob/479dba6857ef0580a315db60bac9b5c61a2c9bb0/specs/mathematical-foundations/EnergyFunctionals.lean) uses one action per policy, policy weights $w$, policy prior $h$, a shared observed term and one future candidate $b_u$ per action. Its generalized functional is

$$
\mathcal F=F_o(q)+D_{\mathrm{KL}}(w\Vert h)
 +\sum_u w_u\left[D_{\mathrm{KL}}(b_u\Vert r_u)+G(b_u)\right].
$$

```python
future = np.stack([B[:, :, u] @ q for u in range(2)])
print(generalized_free_energy(
    0, q, p, A, B, policy_weights=[2/3, 1/3], policy_prior=[1/2, 1/2],
    future_beliefs=future, preferences=c,
))
```

Here $b_u=r_u$ removes the future KL penalty. The full cost is **2.450277**. Policy weights and current belief happen to have the same entries in this example. They describe different random variables.

## What inputs are admissible?

Use nonempty, finite, real arrays and zero-based integer indices. Beliefs, priors, policy weights and preferences are vectors. Future candidates have shape [action, state]. Probability entries must lie in the unit interval with absolute sum tolerance $10^{-12}$. Preserve the stated axes even for one action. A stochastic transpose of a square array may pass numerical validation, so verify axis identities at extraction.

The functions reject missing preference support for a possible outcome, impossible evidence and positive trial mass outside the relevant support. Zero-mass terms contribute zero. Zero-weight policies still require normalized candidate rows. No clipping, smoothing or unrequested normalization is applied. A second step, a masked observation or a controlled observation channel requires a separately specified model.

Run the [regressions](../../../tests/analysis/test_finite_energy.py) with `uv run --extra dev python -m pytest tests/analysis/test_finite_energy.py -q --no-cov`.
