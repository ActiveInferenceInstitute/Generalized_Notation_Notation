#!/usr/bin/env julia

# Run the bundled examples under the already instantiated project.
# Usage: julia --startup-file=no --project=<project> activeinference_runner.jl [output_parent]

using Dates
using Logging
using DelimitedFiles
using Random
using LinearAlgebra
using ActiveInference
using Distributions

# Global configuration
const SCRIPT_VERSION = "1.0.0"

function setup_output_directories(base_dir::String)
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    mkpath(base_dir)
    output_dir = mktempdir(base_dir; prefix="activeinference_outputs_$(timestamp)_", cleanup=false)

    dirs = [
        "logs",
        "data_traces", 
        "models",
        "parameters",
        "simulation_results"
    ]
    
    for dir in dirs
        mkpath(joinpath(output_dir, dir))
    end
    
    return output_dir
end

function save_data_with_metadata(data, filename::String, metadata::Dict)
    """Save data to CSV with comprehensive metadata headers."""
    open(filename, "w") do f
        println(f, "# ActiveInference.jl Data Export")
        println(f, "# Generated: $(now())")
        println(f, "# Script Version: $SCRIPT_VERSION")
        for (key, value) in metadata
            println(f, "# $key: $value")
        end
        println(f, "# Data begins below:")
        
        if isa(data, AbstractMatrix)
            writedlm(f, data, ',')
        elseif isa(data, AbstractVector)
            writedlm(f, reshape(data, length(data), 1), ',')
        else
            println(f, string(data))
        end
    end
    @info "Data saved: $filename" rows=size(data, 1) cols=size(data, 2)
end

function save_trace_csv(data, filename::String, header::Vector{String})
    open(filename, "w") do f
        println(f, "# ActiveInference.jl Trace Data Export")
        println(f, "# Generated: $(now())")
        println(f, "# Script Version: $SCRIPT_VERSION")
        println(f, "# Data columns: $(join(header, ", "))")
        println(f, "# Data begins below:")
        writedlm(f, reshape(header, 1, :), ',')
        writedlm(f, data, ',')
    end
end

# Working Examples (Based on demo_success.jl)
function run_basic_example(output_dir::String)
    """Run basic POMDP example with correct API."""
    @info "Running Basic POMDP Example"
    
    try
        # Use simple dimensions that work with the API
        n_states = [2]
        n_observations = [2] 
        n_controls = [2]
        policy_length = 1
        
        @info "Creating generative model" n_states n_observations n_controls policy_length
        
        # Create informative matrix templates for proper belief updating
        # A matrix: Informative observation model (states reliably generate different observations)
        A = [Float64[0.8 0.2; 0.2 0.8]]  # Diagonal mapping: state 1 → obs 1, state 2 → obs 2
        
        # B matrix: Informative transition model (actions cause state changes)
        B = [zeros(Float64, n_states[1], n_states[1], n_controls[1])]
        B[1][:, :, 1] = [0.8 0.2; 0.2 0.8]  # Action 1: tend to stay in current state
        B[1][:, :, 2] = [0.2 0.8; 0.8 0.2]  # Action 2: tend to switch states
        
        C = [Float64[0.0, 1.0]]  # Preference for observation 2
        D = [Float64[0.5, 0.5]]  # Uniform prior
        
        # Calculate number of policies (for each control factor, we have n_controls[i] possible actions)
        n_policies = prod(n_controls)
        E = ones(n_policies) ./ n_policies  # Uniform policy prior
        
        @info "Matrix templates created successfully"
        @info "A matrix size: $(size(A[1]))"
        @info "B matrix size: $(size(B[1]))"
        
        # Save model structure
        model_file = joinpath(output_dir, "models", "basic_model_structure.csv")
        model_data = [
            ["Component", "Dimensions", "Description"],
            ["A_matrix", string(size(A[1])), "Observation model P(o|s)"],
            ["B_matrix", string(size(B[1])), "Transition model P(s'|s,u)"],
            ["C_vector", string(length(C[1])), "Preferences over observations"],
            ["D_vector", string(length(D[1])), "Prior beliefs over states"],
            ["E_vector", string(length(E)), "Policy priors"]
        ]
        save_data_with_metadata(
            hcat([row[1] for row in model_data[2:end]], [row[2] for row in model_data[2:end]], [row[3] for row in model_data[2:end]]),
            model_file,
            Dict("description" => "Basic POMDP model structure", "n_states" => n_states[1])
        )
        
        # Initialize agent with proper parameters
        settings = Dict(
            "policy_len" => policy_length,
            "n_states" => n_states,
            "n_observations" => n_observations,
            "n_controls" => n_controls
        )
        parameters = Dict(
            "alpha" => 16.0,  # Action precision
            "beta" => 1.0,    # Policy precision
            "gamma" => 16.0,  # Expected free energy precision
            "eta" => 0.1,     # Learning rate
            "omega" => 1.0    # Evidence accumulation rate
        )
        
        @info "Initializing AIF agent"
        aif_agent = init_aif(A, B; C=C, D=D, E=E, settings=settings, parameters=parameters, verbose=false)
        @info "Agent initialization successful"
        
        # Run simulation
        @info "Running simulation steps"
        n_steps = 20
        observations_log = []
        actions_log = []
        beliefs_log = []
        steps_log = []
        
        # Keep the simulated world separate from the agent's estimated state.
        Random.seed!(42)
        state = rand(Categorical(D[1]))
        # A separate forward filter conditions on the recorded actions. It
        # never changes the agent's state, policy selection or random stream.
        prediction = copy(D[1])
        exact_log = Float64[]
        for step in 1:n_steps
            observation = [rand(Categorical(A[1][:, state]))]
            push!(observations_log, observation[1])
            
            # Agent inference and action
            infer_states!(aif_agent, observation)
            infer_policies!(aif_agent)
            sample_action!(aif_agent)
            
            action = Int(aif_agent.action[1])
            mass = prediction .* A[1][observation[1], :]
            posterior = mass / sum(mass)
            push!(exact_log, posterior[1])
            prediction = B[1][:, :, action] * posterior

            state = rand(Categorical(B[1][:, state, action]))
            push!(actions_log, action)
            push!(beliefs_log, aif_agent.qs_current[1][1])  # First state belief
            push!(steps_log, step)
            
            if step % 5 == 0
                @info "Step $step" observation=observation[1] action=aif_agent.action[1] belief=round(aif_agent.qs_current[1][1], digits=3)
            end
        end
        
        # Save results (summary)
        results_data = hcat(steps_log, observations_log, actions_log, beliefs_log)
        save_data_with_metadata(
            results_data,
            joinpath(output_dir, "simulation_results", "basic_simulation.csv"),
            Dict("description" => "Basic simulation: step, observation, action, belief_state_1", "n_steps" => n_steps)
        )
        
        # Save trace
        save_trace_csv(results_data, joinpath(output_dir, "data_traces", "basic_simulation_trace.csv"), ["step", "observation", "action", "belief_state_1"])
        
        # Preserve the legacy trace names with a header for each column.
        trace_dir = joinpath(output_dir, "data_traces")
        save_trace_csv(
            hcat(results_data, exact_log),
            joinpath(trace_dir, "binary_filter_comparison.csv"),
            ["step", "observation", "action", "native_state_1", "exact_state_1"],
        )
        for (name, values, label) in (("beliefs", beliefs_log, "belief_state_1"),
                                      ("actions", actions_log, "action"),
                                      ("observations", observations_log, "observation"))
            for suffix in ("over_time", "trace")
                save_trace_csv(hcat(steps_log, values), joinpath(trace_dir, "$(name)_$(suffix).csv"), ["step", label])
            end
        end

        @info "Basic example completed successfully" n_steps=n_steps
        return true
        
    catch e
        @error "Basic example failed" exception=e
        return false
    end
end

function run_learning_example(output_dir::String)
    """Run parameter learning example."""
    @info "Running Parameter Learning Example"
    
    try
        # Simple learning setup
        n_states = [2]
        n_observations = [2] 
        n_controls = [2]
        policy_length = 1
        
        @info "Creating learning model"
        
        # Create templates using correct API
        A, B, C, D, E = create_matrix_templates(n_states, n_observations, n_controls, policy_length)
        
        # Set up true observation model (target for learning)
        A_true = deepcopy(A)
        A_true[1] = [0.9 0.1; 0.1 0.9]  # Strong diagonal mapping
        
        # Start with uncertain beliefs
        A_init = deepcopy(A)
        A_init[1] = [0.6 0.4; 0.4 0.6]  # Less certain mapping
        
        # Learning priors (concentration parameters)
        pA = deepcopy(A_init)
        pA[1] .*= 2.0  # Concentration parameter
        
        # Agent settings for learning
        settings = Dict(
            "use_param_info_gain" => true,
            "policy_len" => policy_length,
            "modalities_to_learn" => [1]
        )
        
        parameters = Dict(
            "alpha" => 8.0,
            "gamma" => 8.0,
            "lr_pA" => 0.5  # Learning rate
        )
        
        @info "Initializing learning agent"
        aif_agent = init_aif(A_init, B; C=C, D=D, E=E, pA=pA, settings=settings, parameters=parameters, verbose=false)
        
        # Generate learning episodes
        @info "Running learning episodes"
        n_episodes = 30
        learning_data = []
        episodes_log = []
        errors_before_log = []
        errors_after_log = []
        
        Random.seed!(456)  # Reproducibility
        
        @info "Initial A matrix:" A_matrix=round.(aif_agent.A[1], digits=3)
        
        for episode in 1:n_episodes
            # Generate true state and observation using true model
            true_state = rand(1:2)
            obs_probs = A_true[1][:, true_state]
            true_obs = rand(Categorical(obs_probs))
            observation = [true_obs]
            
            # Store pre-learning matrix
            A_before = deepcopy(aif_agent.A[1])
            
            # Agent learning step
            infer_states!(aif_agent, observation)
            infer_policies!(aif_agent) 
            sample_action!(aif_agent)
            update_parameters!(aif_agent)
            
            # Calculate learning metrics
            A_after = aif_agent.A[1]
            error_before = sum(abs.(A_before - A_true[1]))
            error_after = sum(abs.(A_after - A_true[1]))
            
            push!(learning_data, [episode, true_state, true_obs, error_before, error_after])
            push!(episodes_log, episode)
            push!(errors_before_log, error_before)
            push!(errors_after_log, error_after)
            
            if episode % 10 == 0
                @info "Learning episode $episode" error=round(error_after, digits=4) A_matrix=round.(A_after, digits=3)
            end
        end
        
        # Save learning results
        save_data_with_metadata(
            stack(learning_data; dims=1),
            joinpath(output_dir, "parameters", "learning_progress.csv"),
            Dict("description" => "Learning: episode, true_state, observation, error_before, error_after", "n_episodes" => n_episodes)
        )
        
        # Save final learned vs true parameters
        final_comparison = hcat(aif_agent.A[1], A_true[1])
        save_data_with_metadata(
            final_comparison,
            joinpath(output_dir, "parameters", "learned_vs_true.csv"),
            Dict("description" => "Columns 1-2: Learned A matrix, Columns 3-4: True A matrix")
        )
        
        # Save trace and plot data to data_traces
        trace_dir = joinpath(output_dir, "data_traces")
        for name in ("learning_trace", "learning_comparison", "learning_comparison_trace")
            save_trace_csv(hcat(episodes_log, errors_before_log, errors_after_log),
                           joinpath(trace_dir, "$name.csv"), ["episode", "error_before", "error_after"])
        end
        save_trace_csv(hcat(episodes_log, errors_after_log), joinpath(trace_dir, "learning_curve.csv"), ["episode", "error_after"])

        @info "Learning example completed successfully" final_error=sum(abs.(aif_agent.A[1] - A_true[1]))
        return true
        
    catch e
        @error "Learning example failed" exception=e
        return false
    end
end

function run_multi_step_planning_example(output_dir::String)
    """Run multi-step planning example."""
    @info "Running Multi-Step Planning Example"
    
    try
        # Multi-step planning setup
        n_states = [3]  # 3 locations
        n_observations = [3]  # 3 observations
        n_controls = [3]  # 3 actions
        policy_length = 3  # Plan 3 steps ahead
        
        @info "Creating multi-step planning model" policy_length=policy_length
        
        A, B, C, D, E = create_matrix_templates(n_states, n_observations, n_controls, policy_length)
        
        # Set up observation model (identity)
        A[1] = Matrix{Float64}(I, 3, 3)
        
        # Set up transition model (actions move agent) - must sum to 1.0 along first dimension
        B[1][:, :, 1] = [1.0 1.0 1.0; 0.0 0.0 0.0; 0.0 0.0 0.0]  # Action 1: Go to state 1
        B[1][:, :, 2] = [0.0 0.0 0.0; 1.0 1.0 1.0; 0.0 0.0 0.0]  # Action 2: Go to state 2  
        B[1][:, :, 3] = [0.0 0.0 0.0; 0.0 0.0 0.0; 1.0 1.0 1.0]  # Action 3: Go to state 3
        
        # Set preferences (prefer state 3)
        C[1] = [0.0, 0.0, 2.0]
        
        # Start at state 1
        D[1] = [1.0, 0.0, 0.0]
        
        # Initialize agent
        settings = Dict(
            "policy_len" => policy_length,
            "use_utility" => true,
            "use_states_info_gain" => true
        )
        
        parameters = Dict("alpha" => 16.0, "gamma" => 16.0)
        
        
        # Run planning simulation
        @info "Running planning simulation"
        n_trials = 10
        trials_log = []
        rewards_log = []
        actions_log = []
        
        Random.seed!(789)
        
        for trial in 1:n_trials
            # Reset the agent as well as the world, so trial boundaries do
            # not propagate an action from the previous trial into the prior.
            aif_agent = init_aif(A, B; C=C, D=D, E=E, settings=settings, parameters=parameters, verbose=false)
            current_state = 1
            trial_actions = []
            trial_rewards = []
            
            steps_per_trial = 5
            for step in 1:steps_per_trial
                observation = [current_state]  # Perfect observation
                
                # Agent planning and action
                infer_states!(aif_agent, observation)
                infer_policies!(aif_agent)
                sample_action!(aif_agent)
                
                action = aif_agent.action[1]
                push!(trial_actions, action)
                
                # Execute action (simplified transitions)
                current_state = action  # Direct transition to target state
                
                # Calculate reward
                reward = C[1][current_state]
                push!(trial_rewards, reward)
                
                @info "Trial $trial, Step $step" state=current_state action=action reward=reward
            end
            
            push!(trials_log, trial)
            push!(rewards_log, sum(trial_rewards))
            push!(actions_log, length(trial_actions))
        end
        
        # Match the trace: each trial occupies one row.
        trial_summary = hcat(trials_log, rewards_log, actions_log)
        save_data_with_metadata(
            trial_summary,
            joinpath(output_dir, "simulation_results", "planning_summary.csv"),
            Dict("description" => "Planning: trial, total_reward, n_actions", "policy_length" => policy_length)
        )
        
        # Save trace data (all CSV files go to data_traces)
        trace_dir = joinpath(output_dir, "data_traces")
        save_trace_csv(trial_summary, joinpath(trace_dir, "planning_trace.csv"), ["trial", "total_reward", "n_actions"])
        for name in ("planning_rewards", "rewards_trace")
            save_trace_csv(hcat(trials_log, rewards_log), joinpath(trace_dir, "$name.csv"), ["trial", "total_reward"])
        end
        for name in ("planning_actions", "actions_per_trial_trace")
            save_trace_csv(hcat(trials_log, actions_log), joinpath(trace_dir, "$name.csv"), ["trial", "n_actions"])
        end

        @info "Multi-step planning example completed successfully"
        return true
        
    catch e
        @error "Multi-step planning example failed" exception=e
        return false
    end
end

function main(args=ARGS)
    if length(args) > 1
        println(stderr, "Usage: activeinference_runner.jl [output_parent]")
        return 2
    end
    output_dir = setup_output_directories(isempty(args) ? pwd() : abspath(only(args)))
    println("Output directory: $output_dir")
    examples = (run_basic_example, run_learning_example, run_multi_step_planning_example)
    log_file = joinpath(output_dir, "logs", "activeinference_run.log")
    successes = open(log_file, "w") do io
        with_logger(SimpleLogger(io)) do
            @info "ActiveInference.jl examples" version=SCRIPT_VERSION julia=VERSION
            count(examples) do example
                ok = example(output_dir)
                println(example, ok ? " passed" : " failed")
                ok
            end
        end
    end
    println("Successful examples: $successes / $(length(examples))")
    if successes != length(examples)
        println(stderr, "One or more examples failed. See $log_file")
        return 1
    end
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
