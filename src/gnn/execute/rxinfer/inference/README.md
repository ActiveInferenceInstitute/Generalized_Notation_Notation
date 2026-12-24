# RxInfer inference project

This project once offered the RxInfer models without the plotting packages of the
[default project](../README.md). The default project no longer contains them, so
both now lock the same packages. Use the default project for new work. This one
stays so that existing commands and installed copies keep working.

The small [loader](src/GnnRxInferModels.jl) includes the same
[model definitions](../src/GnnRxInferModels.jl). Keep the installed directory
structure intact. Both projects use the same Julia package identity, so start a
fresh Julia process when switching between them.

## Reproduce the native checks

From the repository root with Julia 1.13.5 on a Unix-like system, run

```sh
root=src/gnn/execute/rxinfer
JULIA_LOAD_PATH="@:@stdlib" julia --startup-file=no \
  --project="$root/inference" -e '
    using Pkg
    Pkg.instantiate()
    @assert isnothing(Base.find_package("Plots"))
    using GnnRxInferModels
    include(only(ARGS))
  ' "$root/test_models.jl"
```

For a wheel installation, set `root` to the installed directory before
running the Julia command. This Python lookup checks the selected environment.

```sh
root=$(python -I -c 'from importlib.metadata import distribution
print(distribution("generalized-notation-notation").locate_file("gnn/execute/rxinfer"))')
```

The restricted load path prevents fallback to a user project. On Windows
use `@;@stdlib` as the value of `JULIA_LOAD_PATH`. The common
[test suite](../test_models.jl) checks categorical smoothing against
enumeration, Gaussian conditioning against the information form, native
structured inference and the custom Halfspace rules.

## Keep both projects consistent

Change the default project with Julia Pkg, then copy its `[deps]` and `[compat]`
tables and its `Manifest.toml` here. The
[dependency test](../../../../../tests/execute/test_julia_project_hygiene.py)
fails if the two differ or if a plotting, Qt or FFmpeg package returns.
