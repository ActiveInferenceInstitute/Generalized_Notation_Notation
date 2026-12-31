# bnlearn Executor

Step 12 execution support for the generator-backed bnlearn render target
(``src/gnn/render/bnlearn/bnlearn_renderer.py::generate_bnlearn_code``).

## What it runs

Each rendered model directory contains a ``bnlearn/`` subdirectory with one
Python program per model. For a complete categorical model the program filters the
observations exactly with the source probability tables and fixed actions; see the
[renderer notes](../../render/bnlearn/README.md).
The runner executes it with ``BNLEARN_OUTPUT_DIR`` pointing at the model's
``simulation_data`` directory.

## Dependency gates

| Lane | Requirement | Skip behavior |
|---|---|---|
| Python (`.py`) | `bnlearn` module (`uv sync --extra bnlearn`) | script marked `skipped` with the install hint |
| R (`.R`) | `Rscript` on PATH + R `bnlearn` package | missing runtime or absent package marks the script `skipped` |

An installed R package that fails to load its namespace or attach produces
a `probe_failed` failure. The runner stops before executing the script.

Records always carry explicit `success` / `skipped` / `error` /
`error_type` fields; a timeout produces `error_type: "TimeoutExpired"`.

## Direct R scripts

Step 11 emits Python. The direct runner also accepts a small declarative
profile for trusted R scripts with a `.R` or `.r` suffix. For example,

```r
library(bnlearn)
net <- model2network("[Rain][Wet|Rain]")
print(nodes(net))
print(arcs(net))
```

The validator accepts one complete statement per line, blank lines and
whole-line comments. A literal network uses simple node names, with parents
after `|` separated by `:`. Qualify package functions with `bnlearn::` when
omitting `library(bnlearn)`. Use `print` for a literal, a declared network,
or its `nodes`, `arcs` or `modelstring`. The source must be printable ASCII
plus tabs and line endings, at most 256 KiB and 4,096 characters per line.
Unsupported statements and incomplete scans stop before the package probe.
Rscript starts with its workspace and startup profiles disabled. The static
check does not certify the graph's scientific validity or isolate the host.

## Usage

```python
from gnn.execute.bnlearn import (
    execute_bnlearn_script,
    find_bnlearn_scripts,
    is_bnlearn_available,
    run_bnlearn_scripts,
)

if is_bnlearn_available():
    results = run_bnlearn_scripts(
        "output/11_render_output", "output/12_execute_output/bnlearn"
    )
    failed = [r for r in results if not r["success"] and not r["skipped"]]
```

Step 12 needs no direct call: rendered scripts are discovered and executed by
the standard script path (`execute.detection` + `execute.processor`), and
`plan_execute` classifies bnlearn scripts as `skip_dependency` when the
module is absent.
