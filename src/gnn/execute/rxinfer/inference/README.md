# Run the RxInfer models without a plotting environment

Use this Julia project to call `GnnRxInferModels` directly or repeat its
numerical tests on a machine where you do not need graphics. The small
[loader](src/GnnRxInferModels.jl) includes the same [model definitions](../src/GnnRxInferModels.jl)
as the [default project](../README.md). Keep the installed directory
structure intact. Both projects use the same Julia package identity, so
start a fresh Julia process when switching projects.

| Task | Project relative to the RxInfer directory |
| --- | --- |
| Direct model calls and numerical checks without Plots | `inference` |
| Step 12, generated scripts, setup validation and PNG figures | `.` |

The [trajectory example](../../../../../docs/rxinfer/multiagent_trajectory_planning/README.md)
uses a separate environment. Its shapes and figures depend on Plots.

## Reproduce the native checks

From the repository root with Julia 1.13.5 on a Unix-like system, run

```sh
root=src/gnn/execute/rxinfer
JULIA_LOAD_PATH="@:@stdlib" julia --startup-file=no --history-file=no \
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
structured inference and the custom Halfspace rules. The numerical tests
do not validate generated visualizations.

## Keep both projects consistent

Start from a fresh copy of the full project, its manifest and its
`src` directory in a scratch directory. With that copy active, use Julia
Pkg to remove the single direct dependency `Plots`. Transfer only the
regenerated project and manifest here. Keep the loader and the shared
model source unchanged. Never run the removal in the default project.

The [dependency test](../../../../../tests/execute/test_julia_project_hygiene.py)
computes the complete strong dependency graph from the remaining roots.
Both projects must agree on the identity and version of every retained
package. Omitting Plots also removes the Qt and FFmpeg binary packages
from this graph. The default installation still ships both manifests.
Graph membership alone cannot determine which binaries a process loads.
