# Why does a thermometer change variational free energy?

The same temperature has two numerical descriptions. An observer who changes
from kelvins to degrees Fahrenheit can recover the same posterior in physical
units, yet assign different log densities to the reading. This example makes
the measurement convention explicit and checks the size of that difference.

[Point model](temperature.md) · [Interval model](interval.md) · [Threshold model](threshold.md) · [Consumer and calculation](check.py) · [Transport and numerical tests](../../tests/gnn/test_boundary_example.py)

## Run the comparison

Use the [frozen development environment](../../README.md#runtime-defaults-and-required-profiles)
and run from the repository root.

```sh
uv run --frozen --no-sync gnn validate examples/boundary/temperature.md --strict
uv run --frozen --no-sync gnn validate examples/boundary/interval.md --strict
uv run --frozen --no-sync gnn validate examples/boundary/threshold.md --strict
uv run --frozen --no-sync python examples/boundary/check.py
uv run --frozen --no-sync python -m pytest tests/gnn/test_boundary_example.py -q
```

The strict check validates the GNN document. The example consumer separately
checks its own private declarations. To see why that matters, change only the
unit on the reading from `K` to `degC` in a copy. That text can travel through
every serializer. The calculation refuses it because the model parameters
still describe a kelvin observation.

## Condition on one reading

Let $X$ denote the latent temperature. Let $Y$ be a reading with independent,
zero-mean Gaussian measurement error. Variances in the model are squared
kelvins. The four numerical inputs are read from `InitialParameterization`.

$$
X\sim N(\mu,P),\quad Y\mid X=x\sim N(x,R),\quad
(\mu,P,R,y)=(290,4,1,292).
$$

The exact posterior $q=N(m,V)$ has $m=\mu+P(y-\mu)/(P+R)$ and
$V=PR/(P+R)$. For this observed value, use the variational free energy

$$
F(q,y)=D_{\mathrm{KL}}(q\Vert p_X)
+\tfrac12\left(\log(2\pi R)+\frac{V+(y-m)^2}{R}\right).
$$

The second term is the posterior expectation of the negative log likelihood.
At this posterior $F=-\log p_Y(y)$, where $p_Y$ is a **density** with respect
to numerical temperature. This calculation concerns one observed datum.
[Expected and generalized free energy](../../docs/gnn/advanced/finite_energy.md)
require further choices about future observations, policies and preferences.

## Transform the observation measure

Write $x'=a(x-273.15)+32$ with $a=9/5$ and transform $y$ in the same way.
Means follow this affine map. Variances multiply by $a^2$, and both the
prior and posterior acquire the same Jacobian, so their KL divergence is
unchanged. The observation density satisfies $p_{Y'}(y')=p_Y(y)/a$.
Consequently $F'-F=\log(9/5)\approx 0.587787$ nats.

| Quantity | Kelvin coordinate | Fahrenheit coordinate |
| --- | ---: | ---: |
| Posterior mean | 291.6 | 65.21 |
| Posterior variance | 0.8 | 2.592 |
| Posterior–prior KL in nats | 0.724719 | 0.724719 |
| Variational free energy in nats | 2.123657 | 2.711444 |
| Predictive mass of the same physical interval | 0.119391 | 0.119391 |

The interval extends 0.5 K on either side of the reading, equivalent to
0.9 °F on either side. Multiplying the density by the transformed integration
element cancels the Jacobian. This interval probability is a separate
comparison. The posterior above conditions on the point reading.

### Preserve the residual before translating the scale

The consumer computes the residual $y-\mu$ in kelvins before translating
any absolute temperatures. It converts the posterior mean and variance,
adds $\log(9/5)$ to the point score and retains event probabilities.
The same rule applies to a centred bin and a threshold report.

For a numerical stress test let $\mu=1$ K, $\sigma=2^{-48}$ K and
$P=R=\sigma^2/2$. The reading $y=\mu+5\sigma$ and the prior mean are
distinct in binary64. Converting them separately to Fahrenheit rounds
them to the same value. Subtracting those rounded values would turn a
five-standard-deviation reading into a zero residual. Tests integrate
the bin $[4.5,5.5)$ and its reflection in standardized coordinates and
check both variances, event probabilities and point scores. These scales
test arithmetic, without assuming a physical thermometer with that resolution.

The tests also integrate the joint density at the observation over 20,000
midpoints spanning ten prior standard deviations on either side of the mean.
They recover the evidence density and first two posterior moments without
using the update formulas.

## How small can the diagnostic probability be?

For the point model, let $S=P+R$, $K=P/S$ and $z=(y-\mu)/\sqrt{S}$.
Substituting the exact Gaussian posterior gives

$$
2D_{\mathrm{KL}}(q\Vert p_X)=-\log(1-K)-K+Kz^2,\qquad
2F(q,y)=\log(2\pi S)+z^2.
$$

The mean shift contributes $Kz^2$. The remaining information comes from
the contraction of posterior variance. At the prior mean, $P=10^{-8}$ and
$R=1$, the gain is tiny but the reading is informative. Direct subtraction
can round the KL to zero. For $K\le 1/8$ the consumer sums $K^n/n$ from
$n=2$ to $20$. The omitted positive remainder is at most
$K^{21}/(21(1-K))$. For larger gains the log ratio uses $1+P/R$ so that
a gain rounded to one does not erase the finite sensor variance. The code
also forms the posterior variance by multiplying the smaller variance by a
ratio bounded by one.

A different subtraction affects the one-kelvin comparison interval. With
$P=R=0.5$ the reports 281 K and 299 K are symmetric about 290 K. The
interval around each has mass approximately $9.47848537\times10^{-18}$.
Both upper-tail CDF values can round to one. Reflecting the positive tail
before differencing preserves this symmetry. For very narrow standardized
intervals the comparison reuses the centred integration below when the
exponent bound holds. Probabilities below floating-point range can still
underflow. A zero in this diagnostic cannot establish physical impossibility.

The comparison mass leaves the conditioning event unchanged. In the
299 K example the point score is about 41.41894 nats in kelvin coordinates.
A bin-conditioned posterior would answer a different question and remains
subject to the interval consumer's limits below.

## Condition on a displayed bin

Suppose a display rounds to whole kelvins. A report of 292 K then tells us
that the reading lies in $[291.5,292.5)$. The [interval model](interval.md)
declares `form=interval`, `convention.bin=centred` and a scalar
`half_width`. The half-width is an increment, so 0.5 K becomes 0.9 °F
without an offset. A change of units must transform both endpoints.

Write $S=P+R$, $K=P/S$ and $B=\{y-h\le Y<y+h\}$. With bounds
$a=(y-h-\mu)/\sqrt S$ and $b=(y+h-\mu)/\sqrt S$, let $\phi$ and
$\Phi$ denote the standard normal density and distribution function.
Integrating $z\phi(z)=-\phi'(z)$ and then integrating by parts gives

$$
Z=\Phi(b)-\Phi(a),\qquad
m_B=\frac{\phi(a)-\phi(b)}Z,\qquad
v_B=1+\frac{a\phi(a)-b\phi(b)}Z-m_B^2.
$$

Here $m_B,v_B$ are the conditional moments of the standardized **reading**.
The conditional latent mean and variance follow by averaging the point
update over all readings inside the bin.

$$
E[X\mid B]=\mu+K\sqrt{S}\,m_B,\qquad
\operatorname{Var}(X\mid B)=KR+K^2S v_B.
$$

The event posterior generally has a non-Gaussian shape. Its exact
variational free energy is $-\log Z$. The code computes this value
directly from the event probability, without fitting a Gaussian.

| Quantity given the reported interval | Kelvin coordinate | Fahrenheit coordinate |
| --- | ---: | ---: |
| Posterior mean | 291.573580 | 65.162444 |
| Posterior variance | 0.852563 | 2.762303 |
| Variational free energy in nats | 2.125349 | 2.125349 |

The posterior variance now exceeds 0.8 in squared kelvins. The uncertainty
of the reading inside the bin contributes the additional term. For wide bins the
implementation uses complementary tail probabilities and reflects positive
bins. It limits the calculation to $-6\le a<b\le6$ and
$b-a\ge10^{-3}$. More extreme or narrower reports need their own
numerical analysis and are refused by the example.

For a narrow bin the raw second moment and the squared mean can agree
to many digits. Subtracting them can lose most of the precision of the
posterior variance. For standardized half-width $h \le 1/8$, the example
uses $z=c+ht$ with bin centre $c$ and $-1\le t\le1$. It integrates the
relative density $\exp(-cht-h^2t^2/2)$ and its first two moments in $t$,
then multiplies the conditional variance of $t$ by $h^2$.

The exponent has absolute coefficient sum below $0.8$ in this domain.
Keeping terms through degree 40 in $t$ includes every term from powers
0 through 20 of the exponential series. The omitted coefficients have
absolute sum at most $e^{0.8}0.8^{21}/21! < 5\times10^{-22}$ before
floating-point roundoff. The tests compare both temperature coordinates
with independent Simpson integrals, including bins near both tails.

The tests independently integrate the prior density times the likelihood
of the event. A second check divides the bin into two parts. Their masses
add, their weighted means recover the original mean, and the weighted
variances recover the original variance only after including the variance
between the two means. Reflected bins in the tails have equal scores while
moving the posterior means in opposite directions.

Every direct and registered route must preserve the observation form. A
deliberate change to `point` with the half-width still present fails both
consumers. The private reader alone assigns meaning to these declarations.

## Condition on a single bit

The [threshold instrument](threshold.md) always delivers one of two reports.
A report of `at-or-above` means $Y\ge t$. A report of `below` means $Y<t$.
A missing reading would require a separate model of delivery.

| Reading | Private fields on `reading` | Measurement parameters in K |
| --- | --- | --- |
| Exact value | `form=point` | `observed` |
| Finite bin | `form=interval`, `convention.bin=centred` | `observed`, `half_width` |
| One bit | `form=interval`, `convention.bin=at-or-above` or `convention.bin=below` | `threshold` |

Change only `at-or-above` to `below` in a copy to describe the complementary
event. Both report probabilities sum to one. The same cut point must be used
in both calculations. A point marked with a bin, an absent side or a threshold
supplied as an exact value causes the example consumer to reject the report.

Write $d=1$ for the upper event and $d=-1$ for the lower event. Define
$c=(t-\mu)/\sqrt S$, $z=dc$, $Z=\Phi(-z)$ and $\lambda=\phi(z)/Z$.
Reflection reduces both cases to truncating a standard normal from below
at $z$. The conditional moments of the standardized reading in the original
orientation are

$$
m_d=d\lambda,\qquad v_d=1+\lambda(z-\lambda).
$$

Use the same regression step as for a finite bin. For the upper report at
292 K, $Z=0.185547$, the posterior mean is 292.578185 K and the posterior
variance is 1.478058 squared kelvins. The exact posterior gives 1.684449 nats
in either coordinate. An exact reading of 292 K would instead give a mean of
291.6 K. The calculation supports $|c|\le6$ and uses the smaller tail and
`log1p` to preserve the surprise of an almost certain event.

For a further check, average the two posterior means using their predictive
probabilities. The result is the prior mean. The variance of those means
is the reduction in expected squared error from seeing the bit and estimating
$X$ by its posterior mean. Taking $t=\mu$ makes the reports equiprobable.
Their means are then $\mu\pm P\sqrt{2/(\pi S)}$, so the reduction is
$2P^2/(\pi S)$. The bit retains $2/\pi$ of the reduction obtained with a
full reading. The tests check this ratio and recover the prior variance by
adding the between-report variance to the average posterior variance.

## Read a private extension without changing existing inputs

This example owns the exact private heading `X-GNN-BoundaryTrialV1`.
The [extension convention](../../docs/gnn/reference/gnn_syntax.md#extension-sections)
keeps `BoundaryAnnotation` and `X-NEST-BoundaryAnnotation` separate. Both
remain opaque. Only this example interprets the trial heading.

* Absence opts out. A present body must be nonempty text. Each nonblank
  line gives one parsed variable name, a colon and semicolon-separated
  `key=value` fields. Spaces inside values are preserved.
* Each name must identify exactly one declared variable. The reader rejects
  duplicate declarations, repeated keys, malformed fields and unsupported forms.
* `unit`, `support`, `convention`, named `convention.*` fields and `form`
  can be omitted in the private reader. A question mark records an undeclared
  value. The forms are `point`, `range`, `interval`, `distribution`, `samples`
  and `?`. Unrecognized keys such as `instrument` are reported and retained.
* The thermometer calculation additionally requires its two units, forms,
  conventions, spatial support, scalar declarations, directed edge and
  numerical parameters. Its explicit coordinate change applies only to
  this example.

The tests reopen both units through the registry and the direct serializer
and parser for each format, including Python. They compare extension text and
all projected fields except raw section layout. Some formats omit raw sections
or reorder declarations on the return to Markdown. The tests separately check
the returned section bodies, allow reordering of variable and parameter lines,
and require a one-field unit change to affect each route's semantic digest.

### Check a Step 7 export before using the reading

Step 3 serializers and Step 7 exports serve different purposes. A valid
GraphML or GEXF graph can omit the sensor report. A text summary names the
section but omits its values. The private consumer refuses all three before
calculating a posterior. Existing exports and parser defaults are unchanged.

To check the four supported Step 7 representations, use a fresh directory
containing just the three model files. Run from the repository root.

```sh
work=$(mktemp -d)
mkdir "$work/models"
cp examples/boundary/temperature.md examples/boundary/interval.md examples/boundary/threshold.md "$work/models/"
uv run --frozen --no-sync python src/gnn/3_gnn.py --target-dir "$work/models" --output-dir "$work/out"
uv run --frozen --no-sync python src/gnn/7_export.py --target-dir "$work/models" --output-dir "$work/out" --formats json xml pickle dsl
uv run --frozen --no-sync python examples/boundary/check.py --exports "$work/out/7_export_output"
```

For each model, `reopen_export` reads the exported sections and parses them
again as Markdown. It checks the original declarations, uninterpreted fields
and model semantics before returning a model. The comparison then repeats
the calculation in both coordinates. A changed unit, missing unknown field
or different reporting form fails the check.

JSON and the locally generated pickle carry both `extensions` and
`raw_sections`. Both must agree with the source. The example uses GNN’s
restricted record loader for its own pickle output. XML carries section
lines. DSL is already a Markdown document. Only the authored sections feed
the calculation. This check does not certify every derived field or the
separate GEO-INFER interchange format.

[Issue 432](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/issues/432)
tracks the notation decision, wrapper qualification in MESSAGEix and STURM,
and FEP/Lean inventories. These synthetic data exercise GNN transport and a
local consumer. They confer no authority over a wrapper's interface.
