"""Standalone Julia emitter for source-declared joint Gaussian filtering."""

from __future__ import annotations

import base64
import json
from typing import Any


def generate_rxinfer_joint_gaussian_script(
    source_bytes: bytes, record: dict[str, Any]
) -> str:
    """Embed the canonical source bytes so the runtime can verify their digest."""
    source = base64.b64encode(source_bytes).decode("ascii")
    metadata = base64.b64encode(json.dumps(record).encode("utf-8")).decode("ascii")
    return (
        _HEADER
        + f'\nconst SOURCE_B64 = "{source}"\nconst RECORD_B64 = "{metadata}"\n'
        + _BODY
    )


_HEADER = """#!/usr/bin/env julia
# Native RxInfer joint Gaussian filtering with declared controls and observations.
using Base64
using JSON
using LinearAlgebra
using RxInfer
using SHA
using GnnRxInferModels: continuous_pomdp_model
"""

_BODY = """

function matrix_from_rows(rows)
    reduce(vcat, permutedims.(Vector{Float64}.(rows)))
end

matrix_rows(matrix) = [collect(matrix[i, :]) for i in axes(matrix, 1)]
axis_range(offsets) = (Int(offsets[1]) + 1):Int(offsets[2])

function run_simulation(output_dir=".")
    source_bytes = base64decode(SOURCE_B64)
    result = JSON.parse(String(base64decode(RECORD_B64)))
    if bytes2hex(sha256(source_bytes)) != result["source_spec_sha256"]
        error("joint Gaussian source digest mismatch; regenerate the script from GNN source")
    end
    source = JSON.parse(String(source_bytes))
    F, H, Q, R, control_matrix, prior_cov =
        (matrix_from_rows(source[key]) for key in ("F", "H", "Q", "R", "control_matrix", "prior_cov"))
    posterior_mean = Vector{Float64}(source["prior_mean"])
    posterior_cov = prior_cov
    observations = Vector{Float64}.(source["observations"])
    controls = Vector{Float64}.(source["controls"])
    increments = [control_matrix * action for action in controls]
    means = Vector{Float64}[]
    covariances = Matrix{Float64}[]
    for t in eachindex(observations)
        if t > 1
            posterior_mean = F * posterior_mean + increments[t - 1]
            prediction = F * posterior_cov * F' + Q
            posterior_cov = (prediction + prediction') / 2
        end
        # The observation message update conditions the entire joint state on
        # this reading. The posterior carries cross-agent covariance forward.
        fit = infer(
            model=continuous_pomdp_model(
                F=F, H=H, Q=Q, R=R, D_mean=posterior_mean, D_cov=posterior_cov,
                u=Vector{Float64}[], T=1,
            ),
            data=(y=[observations[t]],), iterations=1, returnvars=KeepLast(),
        )
        marginal = only(fit.posteriors[:s])
        posterior_mean = Vector{Float64}(mean(marginal))
        posterior_cov = Matrix{Float64}(cov(marginal))
        if !all(isfinite, posterior_mean) || !all(isfinite, posterior_cov) ||
            !isapprox(posterior_cov, posterior_cov'; atol=1e-10, rtol=0) ||
            !isposdef(Symmetric(posterior_cov))
            error("Joint Gaussian filtering produced invalid posterior means or covariances")
        end
        push!(means, posterior_mean)
        push!(covariances, posterior_cov)
    end

    layout = source["agent_layout"]
    ids = [agent["id"] for agent in layout]
    merge!(result, Dict(
        "success" => true,
        "dtype" => "float64",
        "conditioning_horizon" => collect(eachindex(observations)),
        "agents" => ids,
        "agent_layout" => layout,
        "observations_continuous" => observations,
        "control_inputs" => controls,
        "state_control_increments" => increments,
        "beliefs" => means,
        "posterior_cov" => matrix_rows.(covariances),
        "beliefs_by_agent" => Dict(),
        "posterior_cov_by_agent" => Dict(),
        "observations_continuous_by_agent" => Dict(),
        "control_inputs_by_agent" => Dict(),
        "state_control_increments_by_agent" => Dict(),
        "validation" => Dict(
            "all_valid" => true,
            "means_and_covariance_finite" => true,
            "posterior_cov_positive_definite" => true,
        ),
        "runtime_metadata" => Dict(
            "rxinfer_version" => string(pkgversion(RxInfer)),
            "julia_version" => string(VERSION),
            "generated_script_sha256" => bytes2hex(sha256(read(@__FILE__))),
            "control_timing" => "control[t] moves state[t] into state[t+1]",
        ),
    ))
    for agent in layout
        ident = agent["id"]
        state = axis_range(agent["state_slice"])
        obs = axis_range(agent["observation_slice"])
        ctl = axis_range(agent["control_slice"])
        result["beliefs_by_agent"][ident] = [v[state] for v in means]
        result["posterior_cov_by_agent"][ident] = [matrix_rows(v[state, state]) for v in covariances]
        result["observations_continuous_by_agent"][ident] = [v[obs] for v in observations]
        result["control_inputs_by_agent"][ident] = [v[ctl] for v in controls]
        result["state_control_increments_by_agent"][ident] = [v[state] for v in increments]
    end
    left, right = (axis_range(agent["state_slice"]) for agent in layout)
    result["posterior_cross_covariance"] = Dict(
        "agents" => ids,
        "values" => [matrix_rows(v[left, right]) for v in covariances],
    )
    mkpath(output_dir)
    mktemp(output_dir) do staged, stream
        JSON.print(stream, result, 2)
        write(stream, '\\n')
        close(stream)
        Base.Filesystem.rename(staged, joinpath(output_dir, "simulation_results.json"))
    end
    return result
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_simulation()
end
"""
