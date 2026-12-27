"""Consistency checks for Stan conditional state costs and sampling receipts."""

from __future__ import annotations

import math
from typing import Any, TypeGuard


def _finite(value: Any) -> TypeGuard[float]:
    return type(value) in (int, float) and math.isfinite(value)


def _series(values: Any, count: int) -> TypeGuard[list[float]]:
    return (
        isinstance(values, list) and len(values) == count and all(map(_finite, values))
    )


def stan_telemetry(data: dict[str, Any]) -> dict[str, Any]:
    """Accept legacy drivers without this extension. Never infer missing diagnostics."""
    if not any(
        k in data
        for k in (
            "stan_diagnostics",
            "stan_conditional_f",
            "stan_conditional_f_quantiles",
        )
    ):
        return {}
    diagnostic = data.get("stan_diagnostics")
    if not isinstance(diagnostic, dict) or diagnostic.get("profile") not in (
        "map",
        "quick",
        "diagnostic",
    ):
        raise ValueError("Unknown Stan profile")
    mode = diagnostic["profile"]
    continuous = data.get("model_kind") == "continuous"
    values = data.get("stan_conditional_f")
    n = data.get("num_timesteps")
    total = data.get("log_lik_mean" if continuous else "log_marginal_mean")
    validation = data.get("validation") or {}
    if (
        type(n) is not int
        or n < 1
        or not _series(values, n)
        or not _finite(total)
        or not math.isclose(math.fsum(values), -total, rel_tol=1e-6, abs_tol=1e-4)
        or data.get("stan_conditional_f_index") != "observation"
        or not data.get("stan_conditional_f_convention")
        or validation.get("conditional_f_ok") is not True
        or validation.get("all_valid") is not True
        or type(diagnostic.get("sampling_seed")) is not int
    ):
        raise ValueError(
            "Inconsistent Stan conditional free energy or sampling receipt"
        )
    result = {"diagnostics": diagnostic}
    if mode != "diagnostic" and "stan_conditional_f_quantiles" in data:
        raise ValueError("Unexpected Stan quantiles")
    if mode == "map":
        if (
            continuous
            or validation.get("map_converged") is not True
            or any(
                key in diagnostic
                for key in ("rhat_max", "chains", "ess_bulk_min", "ess_tail_min")
            )
        ):
            raise ValueError("Invalid Stan MAP receipt")
        return result
    full = mode == "diagnostic"
    rhat = diagnostic.get("rhat_max")
    expected = ("chains", "warmup_per_chain", "draws_per_chain", "coordinates")
    sizes = (4, 800, 1000) if full else (1, 300, 300)
    if (
        any(type(diagnostic.get(k)) is not int for k in expected)
        or tuple(diagnostic[k] for k in expected[:3]) != sizes
        or diagnostic["coordinates"]
        != (1 if continuous else data.get("num_a_est_parameters"))
        or not _finite(rhat)
        or not 0 < rhat < (1.01 if full else 1.1)
        or rhat != data.get("obs_noise_scale_rhat" if continuous else "rhat_max_A_est")
    ):
        raise ValueError("Inconsistent Stan sample counts or R-hat")
    if full:
        quantiles = data.get("stan_conditional_f_quantiles")
        if (
            not isinstance(quantiles, dict)
            or not all(_series(quantiles.get(k), n) for k in ("q05", "q95"))
            or any(
                lo > hi
                for lo, hi in zip(quantiles["q05"], quantiles["q95"], strict=True)
            )
            or not _series(diagnostic.get("ebfmi"), 4)
            or min(diagnostic["ebfmi"]) < 0.30
            or not all(
                _finite(diagnostic.get(k)) and diagnostic[k] >= 400
                for k in ("ess_bulk_min", "ess_tail_min")
            )
            or any(
                type(diagnostic.get(k)) is not int or diagnostic[k] != 0
                for k in ("divergences", "depth_hits")
            )
        ):
            raise ValueError("Invalid Stan diagnostics or conditional cost interval")
        result["conditional_f_quantiles"] = quantiles
    return result
