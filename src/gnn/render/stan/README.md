# Stan Renderer

`src/gnn/render/stan/` renders a GNN model to a **runnable Stan program** plus a
cmdstanpy driver that Step 12 executes.

```mermaid
flowchart LR
    G[canonical gnn_spec] --> K{model_kind}
    K -->|discrete POMDP / HMM| D[HMM forward algorithm<br/>A_est ~ Dirichlet, o/u data]
    K -->|continuous LGSSM| C[Kalman marginal likelihood<br/>obs_noise_scale parameter]
    D --> O[model_stan.stan + model_stan.py]
    C --> O
```

## Usage

```python
from gnn.render.stan import render_gnn_to_stan

ok, message, artifacts = render_gnn_to_stan(gnn_spec, output_dir / "model_stan.py")
# artifacts == [".../model_stan.py", ".../model_stan.stan"]
```

`render_stan(variables, connections)` still exists as a declaration-only
structural sketch (data/parameters blocks plus commented edges); it is not an
inference program and is not what the pipeline executes.

## Discrete models

Data: the observation sequence `o[1:T]` and actions `u[1:T-1]` (simulated by
the driver from the GNN's A/B/D with a seeded uniform-random policy), the
known transition tensor `B[a][s_next, s_prev]` and prior `D`. Parameters: one
simplex per hidden state `A_est[s]` = P(o | s) with a Dirichlet prior
`1 + strength · A[:, s]` (`ModelParameters.stan_dirichlet_strength`, default 20).
The latent chain is marginalised with a vectorised, scaled forward algorithm
(`alpha_t ∝ A[o_t,:] .* (B[u_{t-1}] alpha_{t-1})`); `filtered_state[t]` and
`log_marginal` are transformed parameters. The driver samples with NUTS when
`S·O ≤ stan_nuts_param_budget` (default 1024 simplex parameters) and otherwise
fits the MAP with L-BFGS (`jacobian=True`) so large joint compositions such as
the 729-state stigmergic swarm finish in seconds rather than hours.

## Continuous models

Data: `F, H, Q, R, prior_mean, prior_cov`, observations `y[1:T]` and controls
`u[1:T]`. Parameter: `obs_noise_scale` (lognormal prior) scaling `R`. The
Kalman predict/update recursion is written out in `transformed parameters`
and the innovations' `multi_normal_lpdf` form the likelihood; filtered means
and covariances are returned as transformed parameters.

Execution and the result schema are documented in `src/gnn/execute/stan/`.

## Sampling profiles

Use `options={"profile": "diagnostic", "sampling_seed": 74027}` in Python, or
`--simulation-params '{"stan":{"profile":"diagnostic","sampling_seed":74027}}'`
with Step 11. A positive integer fitting seed up to 2147483647 overrides
the profile default. The generated driver remains self-contained.

| Profile | Default fitting seed | Chains | Warmup and retained draws per chain | Acceptance |
| --- | --- | ---: | --- | --- |
| quick | Simulation seed | 1 | 300 and 300 | Preliminary R-hat below 1.1 |
| diagnostic | 74027 | 4 | 800 and 1000 | R-hat below 1.01, bulk and tail ESS each at least 400, E-BFMI at least 0.30 on each chain, zero divergences and zero depth hits |

The diagnostic profile targets an acceptance probability of 0.9 and maximum
tree depth 10. Parameter checks cover every entry of A_est or the observation
noise scale. They do not certify individual state estimates. The discrete
parameter budget still applies. When it triggers optimization, the receipt
records MAP, the requested profile and the optimization seed. It omits
sample intervals and has no R-hat estimate.
