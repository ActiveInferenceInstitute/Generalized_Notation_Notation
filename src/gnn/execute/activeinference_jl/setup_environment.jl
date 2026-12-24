#!/usr/bin/env julia

"""
ActiveInference.jl environment setup.

Installs exactly the packages locked in this directory's Project.toml and
Manifest.toml. It adds nothing else, so the committed files stay unchanged and
no unreviewed package version reaches the environment.

Usage: julia setup_environment.jl [--verbose] [--force-reinstall] [--validate-only]

--force-reinstall reapplies the locked environment. It never resolves newer versions.
"""

using Pkg
using Dates
using Logging
using TOML

const SETUP_VERSION = "3.0.0"

# Julia 1.12 / DistributionsAD compat workaround (GNN known issue):
# Distributions >= 0.25.127 (2026-06) requires @check_args checks to carry an
# offending value, but DistributionsAD 0.6.58 (archived at
# https://github.com/TuringLang/DistributionsAD.jl) still uses the older
# single-condition form in its ReverseDiff extension. The fix patches the
# installed ext file with the new tuple syntax.
# Can be removed when a fixed DistributionsAD ships.
function patch_distributionsad_reversediff()
    """Fix DistributionsAD ReverseDiff @check_args for Julia 1.12+."""
    found = false
    for depot_dir in DEPOT_PATH
        dad_dir = joinpath(depot_dir, "packages", "DistributionsAD")
        if !isdir(dad_dir)
            continue
        end
        for hash_dir in readdir(dad_dir; join=true)
            ext_file = joinpath(hash_dir, "ext", "DistributionsADReverseDiffExt.jl")
            if isfile(ext_file)
                content = read(ext_file, String)
                old_call = "@check_args(Gamma, α > zero(α) && θ > zero(θ))"
                new_call = "@check_args(Gamma, (α, α > zero(α)), (θ, θ > zero(θ)))"
                if occursin(old_call, content)
                    new_content = replace(content, old_call => new_call)
                    # Ensure writable
                    try; chmod(ext_file, 0o644); catch; end
                    write(ext_file, new_content)
                    @info "✅ Patched $ext_file for Julia 1.12 / DistributionsAD compat"
                    found = true
                end
            end
        end
    end
    if !found
        @info "ℹ️ DistributionsAD not found in depot — may not be installed yet"
    end
    return found
end

struct SetupConfig
    verbose::Bool
    validate_only::Bool
end

function parse_args(args = ARGS)
    unknown = setdiff(
        args,
        ["--verbose", "-v", "--force-reinstall", "--force", "--validate-only", "--validate"],
    )
    isempty(unknown) || error("Unknown option: $(join(unknown, ", "))")
    return SetupConfig(
        "--verbose" in args || "-v" in args,
        "--validate-only" in args || "--validate" in args,
    )
end

"""Direct dependencies of the committed project, the only packages checked."""
required_packages() =
    sort!(collect(keys(TOML.parsefile(joinpath(@__DIR__, "Project.toml"))["deps"])))

function validate_environment()
    failed = String[]
    for package in required_packages()
        try
            Core.eval(Main, Meta.parse("import $package"))
            @debug "Loaded $package"
        catch e
            @warn "Failed to load $package" exception = e
            push!(failed, package)
        end
    end
    isempty(failed) || @warn "Packages that did not load: $(join(failed, ", "))"
    return isempty(failed)
end

function run_setup(config::SetupConfig)
    @info "ActiveInference.jl environment setup v$SETUP_VERSION" julia = VERSION date = now()
    Pkg.activate(@__DIR__)
    if !config.validate_only
        # Patch the extension before anything precompiles it.
        withenv(Pkg.instantiate, "JULIA_PKG_PRECOMPILE_AUTO" => "0")
        patch_distributionsad_reversediff()
    end
    return validate_environment()
end

function main()
    config = parse_args()
    global_logger(ConsoleLogger(stderr, config.verbose ? Logging.Debug : Logging.Info))
    try
        success = run_setup(config)
        success && @info "ActiveInference.jl environment is ready"
        exit(success ? 0 : 1)
    catch e
        @error "ActiveInference.jl setup failed" exception = (e, catch_backtrace())
        exit(1)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
