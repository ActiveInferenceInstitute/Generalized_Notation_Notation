"""Fixed-trace RxInfer code generation for explicitly timed categorical models."""

import json
from typing import Any

from gnn.render.timed_categorical import lower_timed_model

# Treat all source labels and numerical inputs as data. No model strings
# (including names with Julia interpolation characters) are Julia source.
_CHAIN_PROGRAM = r"""
using RxInfer, Distributions, JSON, LinearAlgebra

@model function joint_chain(y, d, B, A)
    s[1] ~ Categorical(d)
    y[1] ~ DiscreteTransition(s[1], A[1])
    for t in 2:length(y)
        s[t] ~ DiscreteTransition(s[t-1], B[t-1])
        y[t] ~ DiscreteTransition(s[t], A[t])
    end
end

# JSON rows are [child][parent], independent of Julia's linear indexing.
as_matrix(rows) = permutedims(reduce(hcat, [Float64.(row) for row in rows]))
"""

_PROGRAM = (
    _CHAIN_PROGRAM
    + r"""
function score(w, law, utility)
    p = law * w
    (outcome=p, utility=dot(p, utility))
end

# DiscreteTransition may floor small messages. Audit every prefix independently
# on the literal matrices. Never replace a failed native result with this check.
function check_law(actual, expected, label)
    all(isfinite, actual) && all(v -> v >= 0, actual) &&
        all(isapprox.(actual, expected; rtol=1e-9, atol=1e-11)) ||
        error("Timed categorical numerical disagreement: $label")
end

function check_score(actual, expected, utility, label)
    check_law(actual.outcome, expected, label)
    isfinite(actual.utility) && isapprox(actual.utility, dot(expected, utility);
        rtol=1e-9, atol=1e-11) || error("Timed categorical numerical disagreement: utility for $label")
end

function audit(prior, steps, sensors, observed, prefixes, filtered, smoothed)
    n = length(observed)
    likelihood = [BigFloat.(sensors[t][argmax(observed[t]), :]) for t in 1:n]
    alpha = Vector{BigFloat}[]
    mass = BigFloat(1)
    for t in 1:n
        predicted = t == 1 ? BigFloat.(prior) : steps[t-1] * last(alpha)
        weighted = predicted .* likelihood[t]
        scale = sum(weighted)
        mass *= scale
        isapprox(prefixes[t], mass; rtol=1e-9, atol=0) ||
            error("Timed categorical numerical disagreement: likelihood at $t")
        push!(alpha, weighted ./ scale)
        check_law(filtered[t], last(alpha), "filter at $t")
    end
    beta = ones(BigFloat, length(prior))
    for t in n:-1:1
        weights = alpha[t] .* beta
        check_law(smoothed[t], weights ./ sum(weights), "smoothing at $t")
        if t > 1
            beta = transpose(steps[t-1]) * (beta .* likelihood[t])
            beta ./= maximum(beta)
        end
    end
    return last(alpha)
end

function evaluate(trace)
    prior = Float64.(trace["prior"])
    steps = as_matrix.(trace["steps"])
    sensors = as_matrix.(trace["sensors"])
    observed = [Float64.(obs) for obs in trace["observed"]]
    prefixes = Float64[]
    filtered = Vector{Float64}[]
    states = Vector{Float64}[]
    for t in eachindex(observed)
        # Terminal smoothing on each prefix gives filtering without future evidence.
        result = infer(model=joint_chain(d=prior, B=steps[1:t-1], A=sensors[1:t]),
                       data=(y=observed[1:t],), showprogress=false, free_energy=true)
        evidence = exp(-only(result.free_energy))
        isfinite(evidence) && evidence > 0 || error("Unrepresentable trace likelihood")
        push!(prefixes, evidence)
        states = map(probvec, result.posteriors[:s])
        push!(filtered, last(states))
    end
    terminal = audit(prior, steps, sensors, observed, prefixes, filtered, states)
    future = as_matrix.(trace["future"])
    laws = as_matrix.(trace["laws"])
    choice = as_matrix(trace["choice"])
    utility = Float64.(trace["utility"])
    prospective = Dict{String, Any}()
    for u in eachindex(future)
        w = future[u] * last(states)
        predicted = future[u] * terminal
        for q in eachindex(laws)
            fixed = score(w, laws[q], utility)
            check_score(fixed, laws[q] * predicted, utility, "intervention")
            if length(laws) == 1
                prospective[string(u-1)] = fixed
            else
                weighted = w .* choice[q, :]
                mass = sum(weighted)
                mass > 0 || error("Cannot condition on a zero-mass choice")
                conditional = score(weighted ./ mass, laws[q], utility)
                reference = predicted .* choice[q, :]
                isapprox(mass, sum(reference); rtol=1e-9, atol=0) ||
                    error("Timed categorical numerical disagreement: choice mass")
                check_score(conditional, laws[q] * (reference ./ sum(reference)), utility, "choice")
                prospective[string(u-1, ",", q-1)] = (intervene=fixed, observe=conditional,
                                                     choice_mass=mass)
            end
        end
    end
    (filtered=filtered, smoothed_joint=states, likelihood=last(prefixes),
     prefix=prefixes, prospective=prospective, axes=trace["axes"],
     state_order=trace["state_order"], schema="gnn_timed_categorical_v1",
     julia=string(VERSION), rxinfer=string(pkgversion(RxInfer)),
     inference="exact sum-product on a joint categorical chain")
end
"""
)


def generate_timed_script(model: dict[str, Any]) -> str:
    """Render a validated trace with source axis order and inference mode in the result."""
    payload = lower_timed_model(model)
    if len(payload["prior"]) < 2:
        raise ValueError(
            "unsupported-timed-categorical: RxInfer requires at least two joint states"
        )
    payload["axes"] = {key: table["axes"] for key, table in model["tables"].items()}
    payload["state_order"] = model["state_order"]
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    return (
        _PROGRAM
        + f'println(JSON.json(evaluate(JSON.parse(String(hex2bytes("{raw.hex()}"))))))\n'
    )
