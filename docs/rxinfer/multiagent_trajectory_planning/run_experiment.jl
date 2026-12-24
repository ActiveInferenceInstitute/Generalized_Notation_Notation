#!/usr/bin/env julia
# Plan trajectories for one environment and save the data.
#
# Usage: julia --startup-file=no --project=. run_experiment.jl [--env=door|wall|combined] [--seed=N] [--output=DIR]
#
# plot_results.py draws the figures from the saved data.

using Dates
include(joinpath(@__DIR__, "TrajectoryPlanning.jl"))

function main(args)
    options = Dict("env" => "combined", "seed" => "42", "output" => "")
    for arg in args
        m = match(r"^--(env|seed|output)=(.+)$", arg)
        isnothing(m) && error("Unknown option $arg; use --env=, --seed= or --output=")
        options[m[1]] = m[2]
    end
    name, seed = options["env"], parse(Int, options["seed"])
    output = options["output"]
    if isempty(output)
        stamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
        output = joinpath("results", stamp, "$(name)_$(seed)")
    end
    TrajectoryPlanning.run_experiment(name, seed; output_dir = output)
end

main(ARGS)
