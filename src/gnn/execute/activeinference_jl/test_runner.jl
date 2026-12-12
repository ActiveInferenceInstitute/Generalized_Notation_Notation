# Native CLI regression, run under the committed ActiveInference.jl project.
using Test, DelimitedFiles

@testset "ActiveInference examples use the locked project and report measured data" begin
    runner = joinpath(@__DIR__, "activeinference_runner.jl")
    inputs = [joinpath(@__DIR__, f) for f in ("Project.toml", "Manifest.toml")]
    before = read.(inputs)
    mktempdir() do dir
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(@__DIR__) $runner $dir`
        summary = read(addenv(cmd, "JULIA_PKG_OFFLINE" => "true"), String)
        @test occursin("Successful examples: 3 / 3", summary)
        @test read.(inputs) == before
        root = only(readdir(dir; join=true))
        data(folder, name) = readdlm(joinpath(root, folder, name), ',', Float64; comments=true)
        function trace(name, header)
            path = joinpath(root, "data_traces", "$name.csv")
            rows, labels = readdlm(path, ',', Float64; comments=true, header=true)
            @test vec(labels) == header
            @test all(isfinite, rows)
            return rows
        end

        basic = data("simulation_results", "basic_simulation.csv")
        @test size(basic) == (20, 4)
        @test basic[:, 1] == 1:20
        @test all(x -> x in (1, 2), basic[:, 2:3])
        @test all(x -> 0 <= x <= 1, basic[:, 4])
        @test trace("basic_simulation_trace", ["step", "observation", "action", "belief_state_1"]) == basic

        paired = trace("binary_filter_comparison",
                       ["step", "observation", "action", "native_state_1", "exact_state_1"])
        @test paired[:, 1:4] == basic
        # Independent unnormalised integer masses. Equal starting odds,
        # likelihood ratios 4 and 1/4, transition odds 4 and 1/4. The
        # single-factor update in ActiveInference 0.1.2 halves log likelihoods.
        for (column, ratio) in ((4, 2), (5, 4))
            a, b = big(1), big(1)
            for row in eachrow(paired)
                a, b = row[2] == 1 ? (ratio * a, b) : (a, ratio * b)
                @test isapprox(row[column], Float64(a // (a + b)); atol=1e-12, rtol=0)
                a, b = 4a + b, a + 4b
                if row[3] == 2
                    a, b = b, a
                end
            end
        end

        progress = data("parameters", "learning_progress.csv")
        matrices = data("parameters", "learned_vs_true.csv")
        @test size(progress) == (30, 5)
        @test progress[:, 1] == 1:30
        @test progress[2:end, 4] ≈ progress[1:end-1, 5]
        @test progress[end, 5] ≈ sum(abs, matrices[:, 1:2] - matrices[:, 3:4])
        @test trace("learning_comparison_trace", ["episode", "error_before", "error_after"]) == progress[:, [1, 4, 5]]

        planning = data("simulation_results", "planning_summary.csv")
        @test size(planning) == (10, 3)
        @test planning[:, 1] == 1:10
        @test all(==(5), planning[:, 3])
        @test all(r -> r in 0:2:10, planning[:, 2])
        @test trace("rewards_trace", ["trial", "total_reward"]) == planning[:, 1:2]
        @test trace("actions_per_trial_trace", ["trial", "n_actions"]) == planning[:, [1, 3]]
    end
end
