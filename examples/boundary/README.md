# Why does a thermometer change variational free energy?

The same temperature has two numerical descriptions. An observer who changes
from kelvins to degrees Fahrenheit can recover the same posterior in physical
units, yet assign different log densities to the reading. This example makes
the measurement convention explicit and checks the size of that difference.

[Model](temperature.md) · [Consumer and calculation](check.py) · [Transport and numerical tests](../../tests/gnn/test_boundary_example.py)

## Run the comparison

Use the [frozen development environment](../../README.md#runtime-defaults-and-required-profiles)
and run from the repository root.

```sh
uv run --frozen --no-sync gnn validate examples/boundary/temperature.md --strict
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

The tests also integrate the joint density at the observation over 20,000
midpoints spanning ten prior standard deviations on either side of the mean.
They recover the evidence density and first two posterior moments without
using the update formulas.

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

[Issue 432](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/issues/432)
tracks the notation decision, wrapper qualification in MESSAGEix and STURM,
and FEP/Lean inventories. These synthetic data exercise GNN transport and a
local consumer. They confer no authority over a wrapper's interface.
