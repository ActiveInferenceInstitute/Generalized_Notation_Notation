"""Compile named categorical factors conditioned on a complete observed trace."""

import json
import math
from collections.abc import Iterable, Mapping
from itertools import product
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from gnn.render.rxinfer.timed_trace import _CHAIN_PROGRAM

_MAX_CELLS = 1_000_000


def _probabilities(values: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf" or raw.shape != shape:
        raise ValueError(f"{label} requires a numeric tensor with shape {shape}")
    data = raw.astype(float)
    totals = data.sum(axis=0)
    if (
        not np.isfinite(data).all()
        or (data < 0).any()
        or (data > 1).any()
        or not np.allclose(totals, 1, rtol=0, atol=1e-3)
    ):
        raise ValueError(f"{label} must be column stochastic")
    return np.asarray(data / totals)


def _factor_product(
    factors: Iterable[ArrayLike], shape: tuple[int, ...], label: str
) -> np.ndarray:
    product_values = np.ones(shape)
    positive = np.ones(shape, dtype=bool)
    with np.errstate(under="ignore"):
        for factor in factors:
            probability = np.asarray(factor, dtype=float)
            product_values *= probability
            positive &= probability > 0
    if np.any(positive & (product_values == 0)):
        raise ValueError(f"{label} positive probability underflows binary64")
    return product_values


def lower_factor_trace(
    parameters: Mapping[str, Any], contract: Mapping[str, Any]
) -> dict[str, Any]:
    """Return finite joint kernels without conflating observations and controls.

    Domains and maps retain their insertion order. Tensor dimensions are
    [child, *parents]. Transition children refer to the next slice. All parents
    refer to the current slice, including the caller-supplied controls.
    """
    if set(contract) != {
        "state",
        "observed",
        "control",
        "prior",
        "emission",
        "transition",
        "trace",
    }:
        raise ValueError("Invalid factor trace contract fields")
    state, observed, control = (
        contract[key] for key in ("state", "observed", "control")
    )
    domains = {**state, **observed, **control}
    if (
        not state
        or not observed
        or len(domains) != len(state) + len(observed) + len(control)
        or any(type(n) is not int or n < 1 for n in domains.values())
    ):
        raise ValueError("Factor trace requires distinct positive categorical domains")
    trace = contract["trace"]
    prior, emission, transition = (
        contract[key] for key in ("prior", "emission", "transition")
    )
    if (
        set(prior) != set(state)
        or set(transition) != set(state)
        or set(emission) != set(observed)
        or set(trace) != set(observed) | set(control)
    ):
        raise ValueError("Factor trace is missing a kernel or evidence channel")
    steps = len(trace[next(iter(observed))])
    n = math.prod(state.values())
    if not 2 <= steps <= 64 or n < 2 or steps * n * (n + 2) > _MAX_CELLS:
        raise ValueError("Factor trace exceeds supported trace or joint-state bounds")
    for name, seq in trace.items():
        if len(seq) != steps or any(
            type(v) is not int or not 0 <= v < domains[name] for v in seq
        ):
            raise ValueError(f"Invalid trace values for {name}")

    choices = np.array(list(product(*(range(size) for size in state.values())))).T
    latent = dict(zip(state, choices, strict=True))

    def kernel(
        child: str, table: tuple[str, list[str]], allowed: set[str]
    ) -> tuple[np.ndarray, list[str]]:
        name, parents = table
        if len(set(parents)) != len(parents) or not set(parents) <= allowed:
            raise ValueError(f"{name} has repeated or unavailable parents")
        shape = (domains[child], *(domains[p] for p in parents))
        return _probabilities(parameters[name], shape, name), parents

    prior_factors = []
    for child, name in prior.items():
        prior_values = np.asarray(parameters[name])
        size = state[child]
        if prior_values.shape == (size, 1):
            prior_values = prior_values[:, 0]
        prior_factors.append(_probabilities(prior_values, (size,), name)[latent[child]])
    priors = _factor_product(prior_factors, (n,), "Prior")

    emissions = {}
    available = set(state) | set(control)
    # Topologically ordered emission children admit same-slice observation parents.
    for child, table in emission.items():
        emissions[child] = kernel(child, table, available)
        available.add(child)
    transitions = {
        child: kernel(child, table, available) for child, table in transition.items()
    }
    sensors, matrices = [], []
    for t in range(steps):
        binding = {**latent, **{name: seq[t] for name, seq in trace.items()}}
        likelihood = _factor_product(
            (
                values[(binding[child], *(binding[p] for p in parents))]
                for child, (values, parents) in emissions.items()
            ),
            (n,),
            f"Emission at step {t}",
        )
        # The observed categorical label is a binary indicator for this slice's
        # full evidence event. Its likelihood is the product of its factor laws.
        sensors.append([likelihood.tolist(), (1 - likelihood).tolist()])
        if t < steps - 1:
            matrix = _factor_product(
                (
                    values[(latent[child][:, None], *(binding[p] for p in parents))]
                    for child, (values, parents) in transitions.items()
                ),
                (n, n),
                f"Transition at step {t}",
            )
            matrices.append(matrix.tolist())
    return {
        "prior": priors.tolist(),
        "steps": matrices,
        "sensors": sensors,
        "state_order": list(state),
        "state_assignments": choices.T.tolist(),
    }


_EVALUATE = r"""
function reference_filter(d, B, A)
    filtered = Vector{BigFloat}[]
    evidence = BigFloat(1)
    for t in eachindex(A)
        predicted = t == 1 ? BigFloat.(d) : B[t-1] * last(filtered)
        weighted = predicted .* A[t][1, :]
        scale = sum(weighted)
        scale > 0 || error("Impossible factor trace at step $t")
        push!(filtered, weighted ./ scale)
        evidence *= scale
    end
    filtered, evidence
end

# DiscreteTransition floors small messages. Compare the native posterior
# against the literal zero-preserving chain within fixed numerical bounds.
function audit_smoothing(smoothed, filtered, B, A)
    future = ones(BigFloat, length(first(filtered)))
    for t in reverse(eachindex(A))
        reference = filtered[t] .* future
        reference ./= sum(reference)
        all(isapprox.(smoothed[t], reference; atol=1e-10, rtol=1e-8)) ||
            error("Factor trace smoothing disagrees with reference at step $t")
        if t > 1
            future = transpose(B[t-1]) * (future .* A[t][1, :])
            future ./= maximum(future)
        end
    end
end

function evaluate_factor_trace(trace)
    d = Float64.(trace["prior"])
    B = as_matrix.(trace["steps"])
    A = as_matrix.(trace["sensors"])
    observed = [[1.0, 0.0] for _ in A]
    filtered, reference_evidence = reference_filter(d, B, A)
    result = infer(model=joint_chain(d=d, B=B, A=A), data=(y=observed,),
                   showprogress=false, free_energy=true)
    likelihood = exp(-only(result.free_energy))
    isfinite(likelihood) && likelihood > 0 || error("Unrepresentable trace likelihood")
    isapprox(likelihood, reference_evidence; rtol=1e-8, atol=0) ||
        error("Factor trace likelihood disagrees with reference")
    smoothed = map(probvec, result.posteriors[:s])
    audit_smoothing(smoothed, filtered, B, A)
    (schema="gnn_factor_trace_v1", smoothed_joint=smoothed,
     likelihood=likelihood, state_order=trace["state_order"],
     state_assignments=trace["state_assignments"], julia=string(VERSION),
     rxinfer=string(pkgversion(RxInfer)))
end
"""


def generate_factor_trace_script(
    parameters: Mapping[str, Any], contract: Mapping[str, Any]
) -> str:
    """Emit a real RxInfer smoothing program, with contract inputs as data."""
    payload = lower_factor_trace(parameters, contract)
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    return (
        _CHAIN_PROGRAM
        + _EVALUATE
        + f'println(JSON.json(evaluate_factor_trace(JSON.parse(String(hex2bytes("{raw.hex()}"))))))\n'
    )
