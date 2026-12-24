module TrajectoryPlanning

using LinearAlgebra
using RxInfer
using LogExpFunctions
using StableRNGs
using Dates
using Statistics
using DelimitedFiles

export run_all_experiments, run_experiment

#
# Environment structures and functions
#

# A simple struct to represent a rectangle, which is defined by its center (x, y) and size (width, height)
Base.@kwdef struct Rectangle
    center::Tuple{Float64, Float64}
    size::Tuple{Float64, Float64}
end

# A simple struct to represent an environment, which is defined by a list of obstacles,
# and in this demo the obstacles are just rectangles
Base.@kwdef struct Environment
    obstacles::Vector{Rectangle}
end

# Agent plan, encodes start and goal states
Base.@kwdef struct Agent
    radius::Float64
    initial_position::Tuple{Float64, Float64}
    target_position::Tuple{Float64, Float64}
end

#
# Model functions
#

# Define the probabilistic model for obstacles using halfspace constraints
struct Halfspace end

@define_factor_node(node = Halfspace, type = Stochastic, interfaces = [:out, :a, :σ2, :γ])

# rule specification
@define_message_update_rule(
    node = Halfspace, target = :out,
    args = (q[:a]::Any, q[:σ2]::Any, q[:γ]::Any),
    body = (args) -> NormalMeanVariance(
        mean(args.q[:a]) + mean(args.q[:γ]) * mean(args.q[:σ2]), mean(args.q[:σ2])
    ),
)

@define_message_update_rule(
    node = Halfspace, target = :σ2,
    args = (q[:out]::Any, q[:a]::Any, q[:γ]::Any),
    body = (args) -> BayesBase.TerminalProdArgument(PointMass(
        sqrt(abs2(mean(args.q[:out]) - mean(args.q[:a])) + var(args.q[:out])) / mean(args.q[:γ])
    )),
)

softmin(x; l=10) = -logsumexp(-l .* x) / l

# state here is a 4-dimensional vector [x, y, vx, vy]
function distance(r::Rectangle, state)
    if abs(state[1] - r.center[1]) > r.size[1] / 2 || abs(state[2] - r.center[2]) > r.size[2] / 2
        # outside of rectangle
        dx = max(abs(state[1] - r.center[1]) - r.size[1] / 2, 0)
        dy = max(abs(state[2] - r.center[2]) - r.size[2] / 2, 0)
        return sqrt(dx^2 + dy^2)
    else
        # inside rectangle
        return max(abs(state[1] - r.center[1]) - r.size[1] / 2, abs(state[2] - r.center[2]) - r.size[2] / 2)
    end
end

function distance(env::Environment, state)
    return softmin([distance(obstacle, state) for obstacle in env.obstacles])
end

# Helper function, distance with radius offset
function g(environment, radius, state)
    return distance(environment, state) - radius
end

# Helper function, finds minimum distances between agents pairwise
function h(environment, radiuses, states...)
    # Calculate pairwise distances between all agents
    distances = Real[]
    n = length(states)

    for i in 1:n
        for j in (i+1):n
            push!(distances, norm(states[i] - states[j]) - radiuses[i] - radiuses[j])
        end
    end

    return softmin(distances)
end

# For more details about the model, please refer to the original paper
@model function path_planning_model(environment, agents, goals, nr_steps)

    # Model's parameters are fixed, refer to the original 
    # paper's implementation for more details about these parameters
    local dt = 1
    local A  = [1 dt 0 0; 0 1 0 0; 0 0 1 dt; 0 0 0 1]
    local B  = [0 0; dt 0; 0 0; 0 dt]
    local C  = [1 0 0 0; 0 0 1 0]
    local γ  = 1

    local control
    local state
    local path   
    
    # Extract radiuses of each agent in a separate collection
    local rs = map((a) -> a.radius, agents)

    # Model is fixed for 4 agents
    for k in 1:4

        # Prior on state, the state structure is 4 dimensional, where
        # [ x_position, x_velocity, y_position, y_velocity ]
        state[k, 1] ~ MvNormal(mean = zeros(4), covariance = 1e2I)

        for t in 1:nr_steps

            # Prior on controls
            control[k, t] ~ MvNormal(mean = zeros(2), covariance = 1e-1I)

            # State transition
            state[k, t+1] ~ A * state[k, t] + B * control[k, t]

            # Path model, the path structure is 2 dimensional, where 
            # [ x_position, y_position ]
            path[k, t] ~ C * state[k, t+1]

            # Environmental distance
            zσ2[k, t] ~ GammaShapeRate(3 / 2, γ^2 / 2)
            z[k, t]   ~ g(environment, rs[k], path[k, t])
            
            # Halfspase priors were defined previousle in this experiment
            z[k, t] ~ Halfspace(0, zσ2[k, t], γ)

        end

        # goal priors (indexing reverse due to definition)
        goals[1, k] ~ MvNormal(mean = state[k, 1], covariance = 1e-5I)
        goals[2, k] ~ MvNormal(mean = state[k, nr_steps+1], covariance = 1e-5I)

    end

    for t = 1:nr_steps

        # observation constraint
        dσ2[t] ~ GammaShapeRate(3 / 2, γ^2 / 2)
        d[t] ~ h(environment, rs, path[1, t], path[2, t], path[3, t], path[4, t])
        d[t] ~ Halfspace(0, dσ2[t], γ)

    end

end

@constraints function path_planning_constraints()
    # Mean-field variational constraints on the parameters
    q(d, dσ2) = q(d)q(dσ2)
    q(z, zσ2) = q(z)q(zσ2)
end

function path_planning(; environment, agents, nr_iterations = 350, nr_steps = 40, seed = 42,
                       output_dir = ".", logger=nothing)
    log_message("Starting path planning inference...", logger)
    # Fixed number of agents
    nr_agents = 4

    # Form goals compatible with the model
    goals = hcat(
        map(agents) do agent
            return [
                [ agent.initial_position[1], 0, agent.initial_position[2], 0 ],
                [ agent.target_position[1], 0, agent.target_position[2], 0 ]
            ]
        end...
    )
    
    rng = StableRNG(seed)
    
    # Initialize variables, more details about initialization 
    # can be found in the original paper
    init = @initialization begin

        q(dσ2) = repeat([PointMass(1)], nr_steps)
        q(zσ2) = repeat([PointMass(1)], nr_agents, nr_steps)
        q(control) = repeat([PointMass(0)], nr_steps)

        μ(state) = MvNormalMeanCovariance(randn(rng, 4), 100I)
        μ(path) = MvNormalMeanCovariance(randn(rng, 2), 100I)

    end

    # Define approximation methods for the non-linear functions used in the model
    # `Linearization` is a simple and fast approximation method, but it is not
    # the most accurate one. For more details about the approximation methods,
    # please refer to the RxInfer documentation
    door_algorithm = @algorithm begin
        h() -> Linearization()
        g() -> Linearization()
    end

    log_message("Running inference with $(nr_iterations) iterations...", logger)
    results = infer(
        model 			= path_planning_model(environment = environment, agents = agents, nr_steps = nr_steps),
        data  			= (goals = goals, ),
        initialization  = init,
        constraints 	= path_planning_constraints(),
        algorithm 		= door_algorithm,
        iterations 		= nr_iterations,
        returnvars 		= KeepLast(), 
        options         = (limit_stack_depth = 300, warn = false)
    )
    log_message("Inference completed.", logger)
    
    # Extract and return mean paths and controls
    paths = mean.(results.posteriors[:path])
    path_vars = var.(results.posteriors[:path])
    controls = mean.(results.posteriors[:control])
    
    # Save path data
    paths_matrix = reshape(paths, nr_agents, nr_steps)
    controls_matrix = reshape(controls, nr_agents, nr_steps)
    path_vars_matrix = reshape(path_vars, nr_agents, nr_steps)
    
    # Save raw data for further analysis
    save_run(environment, agents, paths_matrix, controls_matrix, path_vars_matrix, output_dir, logger)
    
    return (
        paths = paths_matrix,
        controls = controls_matrix,
        path_vars = path_vars_matrix,
        result = results
    )
end

# One "agent,step,x,y" row per position, control or variance
function save_series(series, path)
    open(path, "w") do f
        for k in axes(series, 1), t in axes(series, 2)
            println(f, "$k,$t,$(series[k, t][1]),$(series[k, t][2])")
        end
    end
end

# Save everything that plot_results.py needs to draw the run
function save_run(environment, agents, paths, controls, path_vars, output_dir=".", logger=nothing)
    save_series(paths, joinpath(output_dir, "paths.csv"))
    save_series(controls, joinpath(output_dir, "controls.csv"))
    save_series(path_vars, joinpath(output_dir, "uncertainties.csv"))

    # center x, center y, width, height
    open(joinpath(output_dir, "obstacles.csv"), "w") do f
        for o in environment.obstacles
            println(f, join((o.center..., o.size...), ","))
        end
    end

    # radius, start x, start y, target x, target y
    open(joinpath(output_dir, "agents.csv"), "w") do f
        for a in agents
            println(f, join((a.radius, a.initial_position..., a.target_position...), ","))
        end
    end
    log_message("Saved run data to $output_dir", logger)
end

#
# Logging and output management
#

# Utility function to create timestamp-based directory
function create_timestamped_dir(base_dir="results")
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    output_dir = joinpath(base_dir, timestamp)
    mkpath(output_dir)
    return output_dir
end

# Simple logger to both console and file
mutable struct DualLogger
    log_file::Union{IOStream, Nothing}
    
    function DualLogger(log_path)
        mkpath(dirname(log_path))
        log_file = open(log_path, "w")
        new(log_file)
    end
end

function close_logger(logger::DualLogger)
    if logger.log_file !== nothing
        close(logger.log_file)
        logger.log_file = nothing
    end
end

function log_message(message, logger::Union{DualLogger, Nothing}=nothing)
    # Always print to console
    println(message)
    
    # If logger is provided, also write to log file
    if logger !== nothing && logger.log_file !== nothing
        println(logger.log_file, message)
        flush(logger.log_file)
    end
end

#
# Experiment functions
#

# Create standard environments
function create_door_environment()
    return Environment(obstacles = [
        Rectangle(center = (-40, 0), size = (70, 5)),
        Rectangle(center = (40, 0), size = (70, 5))
    ])
end

function create_wall_environment()
    return Environment(obstacles = [
        Rectangle(center = (0, 0), size = (10, 5))
    ])
end

function create_combined_environment()
    return Environment(obstacles = [
        Rectangle(center = (-50, 0), size = (70, 2)),
        Rectangle(center = (50, -0), size = (70, 2)),
        Rectangle(center = (5, -1), size = (3, 10))
    ])
end

# Create standard agents
function create_standard_agents()
    return [
        Agent(radius = 2.5, initial_position = (-4, 10), target_position = (-10, -10)),
        Agent(radius = 1.5, initial_position = (-10, 5), target_position = (10, -15)),
        Agent(radius = 1.0, initial_position = (-15, -10), target_position = (10, 10)),
        Agent(radius = 2.5, initial_position = (0, -10), target_position = (-10, 15))
    ]
end

const ENVIRONMENTS = Dict(
    "door" => create_door_environment,
    "wall" => create_wall_environment,
    "combined" => create_combined_environment,
)

# Plan one environment and seed, and save its data and summary in `output_dir`
function run_experiment(name, seed; output_dir, agents = create_standard_agents(), logger = nothing, kwargs...)
    haskey(ENVIRONMENTS, name) || error("Unknown environment \"$name\"; use door, wall or combined")
    environment = ENVIRONMENTS[name]()
    mkpath(output_dir)
    log_message("Planning the $name environment with seed $seed...", logger)
    result = path_planning(; environment, agents, seed, output_dir, logger, kwargs...)
    generate_experiment_summary(; environment, agents, result, output_dir, logger)
    return result
end

# Generate a comprehensive summary of the experiment
function generate_experiment_summary(; environment, agents, result, output_dir=".", logger=nothing)
    log_message("Generating experiment summary...", logger)
    
    summary_file = joinpath(output_dir, "experiment_summary.txt")
    open(summary_file, "w") do f
        println(f, "# Experiment Summary")
        println(f, "Generated at: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))")
        println(f, "")
        
        println(f, "## Environment")
        println(f, "Number of obstacles: $(length(environment.obstacles))")
        for (i, obstacle) in enumerate(environment.obstacles)
            println(f, "  Obstacle $i: center=$(obstacle.center), size=$(obstacle.size)")
        end
        println(f, "")
        
        println(f, "## Agents")
        for (i, agent) in enumerate(agents)
            println(f, "  Agent $i: radius=$(agent.radius)")
            println(f, "    Initial position: $(agent.initial_position)")
            println(f, "    Target position: $(agent.target_position)")
            
            # Calculate path length
            path_length = 0.0
            for t in 1:(size(result.paths, 2)-1)
                path_length += norm(result.paths[i, t+1] - result.paths[i, t])
            end
            println(f, "    Path length: $(round(path_length, digits=2))")
            
            # Calculate average control magnitude
            avg_control = mean([norm(control) for control in result.controls[i, :]])
            println(f, "    Average control magnitude: $(round(avg_control, digits=4))")
            
            # Calculate average uncertainty
            avg_uncertainty = mean([sqrt(var[1] + var[2]) for var in result.path_vars[i, :]])
            println(f, "    Average position uncertainty: $(round(avg_uncertainty, digits=4))")
            println(f, "")
        end
    end
    
    log_message("Experiment summary saved to $summary_file", logger)
end

# Run every environment with both seeds, each in its own folder
function run_all_experiments(; output_dir = create_timestamped_dir(), kwargs...)
    logger = DualLogger(joinpath(output_dir, "experiment.log"))
    try
        for name in ("door", "wall", "combined"), seed in (42, 123)
            run_experiment(name, seed; output_dir = joinpath(output_dir, "$(name)_$(seed)"), logger, kwargs...)
        end
        log_message("All experiments completed. Results saved to: $output_dir", logger)
    finally
        close_logger(logger)
    end
    return output_dir
end

end # module TrajectoryPlanning
