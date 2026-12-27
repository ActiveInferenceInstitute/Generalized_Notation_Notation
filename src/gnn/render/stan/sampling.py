"""Shared, standalone CmdStan driver source for both model families."""

from __future__ import annotations

from typing import Any


def sampling_support(settings: dict[str, Any]) -> str:
    """Keep simulation and inference seeds independent in both emitted scripts."""
    profile = settings.get("profile", "quick")
    seed = settings.get("sampling_seed", 74027 if profile == "diagnostic" else None)
    return (
        f"PROFILE = {profile!r}\nSAMPLING_SEED = {seed if seed is not None else 'RANDOM_SEED'}\n"
        + _SUPPORT
    )


_SUPPORT = """
DIAGNOSTIC = PROFILE == "diagnostic"
CHAINS, WARMUP, DRAWS = (4, 800, 1000) if DIAGNOSTIC else (1, 300, 300)


def sample(model, data_path, output_dir, coordinates):
    fit = model.sample(
        data=str(data_path), chains=CHAINS, parallel_chains=min(CHAINS, 2),
        iter_warmup=WARMUP, iter_sampling=DRAWS, seed=SAMPLING_SEED,
        show_progress=False, show_console=False, output_dir=str(output_dir / "cmdstan"),
        **({"adapt_delta": 0.9, "max_treedepth": 10} if DIAGNOSTIC else {}),
    )
    summary = fit.summary(sig_figs=8).loc[coordinates]
    diagnostic = dict(profile=PROFILE, sampling_seed=SAMPLING_SEED, chains=CHAINS,
                      warmup_per_chain=WARMUP, draws_per_chain=DRAWS,
                      coordinates=len(coordinates))
    checks = {}

    def extreme(column, reducer):
        values = np.asarray(summary[column], dtype=float)
        return float(reducer(values)) if np.isfinite(values).all() else None

    rhat = extreme("R_hat", np.max)
    diagnostic["rhat_max"] = rhat
    checks["rhat_ok"] = rhat is not None and 0 < rhat < (1.01 if DIAGNOSTIC else 1.1)
    if DIAGNOSTIC:
        for key in ("ESS_bulk", "ESS_tail"):
            minimum = extreme(key, np.min)
            diagnostic[key.lower() + "_min"] = minimum
            checks[key.lower() + "_ok"] = minimum is not None and minimum >= 400
        methods = fit.method_variables()
        for name in ("energy__", "divergent__", "treedepth__"):
            series = np.asarray(methods[name])
            if series.shape != (DRAWS, CHAINS) or not np.isfinite(series).all():
                raise ValueError("Incomplete CmdStan diagnostics for " + name)
        energy = methods["energy__"]
        with np.errstate(divide="ignore", invalid="ignore"):
            bfmi = np.mean(np.diff(energy, axis=0)**2, axis=0) / np.var(energy, axis=0)
        diagnostic["ebfmi"] = [float(x) if np.isfinite(x) else None for x in bfmi]
        diagnostic["divergences"] = int(np.count_nonzero(methods["divergent__"]))
        diagnostic["depth_hits"] = int(np.count_nonzero(methods["treedepth__"] >= 10))
        checks["ebfmi_ok"] = bool(np.isfinite(bfmi).all() and np.min(bfmi) >= 0.30)
        checks["no_divergences"] = diagnostic["divergences"] == 0
        checks["no_depth_hits"] = diagnostic["depth_hits"] == 0
    label = f"NUTS via CmdStan ({CHAINS} chains, {WARMUP} warmup, {DRAWS} draws per chain)"
    return fit.stan_variables(), diagnostic, checks, label


def conditional_cost(draws, likelihood, checks):
    # At fixed parameters the forward and Kalman posteriors attain the
    # conditional state free energy. Average the costs, not the parameters.
    costs = np.asarray(draws["state_cost"], dtype=float).reshape(-1, T)
    totals = np.asarray(draws[likelihood], dtype=float).reshape(-1)
    checks["conditional_f_ok"] = bool(
        len(costs) == len(totals) and np.isfinite(costs).all()
        and np.allclose(costs.sum(axis=1), -totals, rtol=1e-6, atol=1e-4)
    )
    result = {
        "stan_conditional_f": costs.mean(axis=0).tolist(),
        "stan_conditional_f_index": "observation",
        "stan_conditional_f_convention": "mean negative conditional log predictive density at fitted parameters (nats)",
    }
    if DIAGNOSTIC and len(costs) > 1:
        result["stan_conditional_f_quantiles"] = dict(zip(
            ("q05", "q95"), np.quantile(costs, (0.05, 0.95), axis=0).tolist()
        ))
    return result
"""
