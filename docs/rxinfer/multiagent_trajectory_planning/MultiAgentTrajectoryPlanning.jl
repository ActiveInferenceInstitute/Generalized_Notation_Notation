# Plan trajectories for the door, wall and combined environments, two seeds each.
# Based on the "Multi-agent Trajectory Planning" notebook in RxInferExamples.jl.
#
# Usage: julia --startup-file=no --project=. MultiAgentTrajectoryPlanning.jl
#
# plot_results.py draws the figures from the saved data.

include(joinpath(@__DIR__, "TrajectoryPlanning.jl"))

TrajectoryPlanning.run_all_experiments()
