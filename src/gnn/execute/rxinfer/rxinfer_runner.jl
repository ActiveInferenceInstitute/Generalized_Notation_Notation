#!/usr/bin/env julia

# Python dispatch still sends legacy *_config.toml files to this entry point.
# A TOML sidecar has no supported mapping to the rendered RxInfer graph and
# observed data. Keep the command available so callers receive a clear failure.
function main(args=ARGS)
    if length(args) != 1
        println(stderr, "Usage: rxinfer_runner.jl <config.toml>")
        return 2
    end
    input = only(args)
    if !isfile(input)
        println(stderr, "Configuration file not found: $input")
        return 2
    end

    println(stderr, "Unsupported RxInfer TOML execution: $input")
    println(stderr, "Render with target 'rxinfer' and execute the generated *_rxinfer.jl script.")
    println(stderr, "For the separate four-agent example, run test_model.jl in ",
            "docs/rxinfer/multiagent_trajectory_planning with its own Julia project.")
    return 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
