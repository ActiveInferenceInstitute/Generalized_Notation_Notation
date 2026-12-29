# GNN CLI Module

## Overview

Unified command-line interface for the GNN pipeline. Provides subcommands for running, validating, rendering, templating, and managing GNN models.

**Entry point**: `gnn = "gnn.cli:main"` (defined in `pyproject.toml`)

Programmatic calls preserve caller-owned output streams. On Python 3.14, parser
construction disables automatic color detection for a closed stdout, including
subparsers, so the existing command error is reported without probing its file
descriptor or replacing the stream.

## Subcommands

| Command | Description |
|---------|-------------|
| `gnn run` | Execute the full 25-step pipeline |
| `gnn run --resume` | Continue the output directory's checkpoint using the same inputs, configuration, and step selection |
| `gnn validate <file>` | Validate a GNN file (sections, state-space, connections, dimensions) |
| `gnn parse <file>` | Parse a GNN file and output JSON/YAML/summary |
| `gnn extract <file>` | Extract the POMDP state space as structured JSON (`--strict`/`--no-strict`, `--compact`, `--json` standard envelope) |
| `gnn render <file>` | Render a GNN file to a specific framework (pymdp, rxinfer, jax, etc.); `--json` emits the standard envelope |
| `gnn report` | Generate pipeline report from existing outputs |
| `gnn replay --output-dir <run>` | Verify retained manifests and emit the deterministic recorded trace digest. Use `--expected-run-id <id>` to require a specific retained run ID. |
| `gnn witness <file> --results <result> --program <script>` | Compare independently read source semantics with native reported values; optional `--output` writes a v2 receipt |
| `gnn witness --verify <receipt>` | Recompute all numerical evidence from retained bytes; refuse altered or nonpassing records |
| `gnn reproduce <hash>` | Re-run from a previous run hash (content-addressable) |
| `gnn capabilities` | Print the `gnn-capabilities/v1` document: formats, frameworks with their admitted model kinds, model kinds, extension sections and contract versions; `--kinds flat,factored` adds the frameworks that admit that kind set; `--json` emits the standard envelope |
| `gnn preflight` | Run environment & config checks |
| `gnn health` | Show renderer generator-module availability and environment preflight status |
| `gnn health --strict` | Exit nonzero when environment preflight reports errors |
| `gnn serve --surface jobs` | Start long-running services; `--surface` selects `runs` (default), `jobs`, `both` (jobs on port+1), or `website` (static server, port 8090) |
| `gnn templates list` | List maintained local GNN templates with checksums |
| `gnn templates show <name>` | Show one maintained template record |
| `gnn models list` | Query the local model registry |
| `gnn pull <name>` | Copy a maintained template into an input directory |
| `gnn lsp` | Launch GNN Language Server (stdio) |
| `gnn watch <dir>` | Monitor directory and live-reparse on file change |
| `gnn graph <file>` | Generate dependency graph from multi-model files |
| `gnn gui` | Run Step 22 GUI processing: headless artifacts or interactive GUI servers (--gui-types, --interactive) |
| `gnn mcp list` | List registered MCP tools (`--json` for the standard envelope) |
| `gnn mcp info <name>` | Show one MCP tool's registry record |

Exit codes follow one contract: `0` is success, `1` is error, and `2` is a
completed command with warnings, validation findings, or degraded readiness.

`gnn run` accepts `--parallel`, `--consolidated-steps`, `--strict`, `--file-workers`
and `--step-workers` and delegates
to the shared owned invocation. `--only-steps` must contain unique registered
integers; an empty option, unknown steps and duplicates fail before dispatch.
Omit it to select all steps. Required prerequisites are included automatically.
An explicitly empty model selection remains skipped work. Renderer choices come
from the shared live inventory; generated code does not establish native runtime
readiness. Backend options reject unknown keys, coercions and invalid limits.

## Usage

```bash
# Full pipeline
gnn run --target-dir input/gnn_files --only-steps 3 5 11 12 --verbose

# Validate a model
gnn validate input/gnn_files/discrete/actinf_pomdp_agent.md --strict

# Parse to JSON
gnn parse input/gnn_files/discrete/actinf_pomdp_agent.md

# Extract the POMDP state space as JSON (pretty by default)
gnn extract input/gnn_files/discrete/actinf_pomdp_agent.md
gnn extract input/gnn_files/discrete/actinf_pomdp_agent.md --no-strict --compact

# Extract wrapped in the standard CLI JSON envelope
gnn extract input/gnn_files/discrete/actinf_pomdp_agent.md --json

# Check environment
gnn preflight
gnn health
gnn health --strict

# Inspect and dry-run template installation
gnn templates list
gnn templates show pomdp-gridworld-3x3
gnn pull pomdp-gridworld-3x3 --output-dir /tmp/gnn-pull --dry-run

# Start the API: gnn serve [--surface runs|jobs|both|website]; both runs the jobs surface on port+1
gnn serve --surface jobs

# Inspect the MCP tool surface
gnn mcp list
gnn mcp info cli.health
```

## Architecture

The CLI module is a thin dispatcher — each subcommand delegates to the corresponding module's public API:

- `run` → `main.main()`
- `validate` → `gnn.schema` section/state-space/connection/dimension checks plus `validation.validate_content()` shared semantic evidence. JSON includes `data.semantic`. Findings retain exit code 2, or 1 with `--strict`.
- `parse` → `gnn.schema.parse_state_space()` + `gnn.frontmatter.parse_frontmatter()`
- `extract` → `gnn.extract.extract_to_json()` (lazy import; emits a structured error envelope when the extractor is unavailable)
- `render` → `render.process_render()`
- `report` → `report.pipeline_report.generate_pipeline_report()`
- `replay` → `pipeline.run_manifest.replay_run_manifest()`
- `capabilities` → `gnn.capabilities.capabilities()` + `admission_document()` (stdlib leaves; no renderer or NumPy import)
- `reproduce` → `pipeline.hasher.lookup_run()` + `main.main(override_args=...)`
- `preflight` → `pipeline.preflight.run_preflight()`
- `health` → `render.health.check_renderers()` + `pipeline.preflight.check_environment()`
- `serve` → `api.app.start_server()` (surface `runs`), `api.server.run_server()` (surface `jobs`), or `both` (binds both ports before starting, serves jobs on port+1, and stops the peer if either listener exits)
- `templates` / `pull` → `cli.templates` maintained template index, checksum, and copy helpers
- `models` → `model_registry.registry.ModelRegistry`
- `lsp` → `gnn.cli.lsp.start_lsp()`: canonical pygls server (`gnn.lsp`) when pygls is importable, pygls-free JSON-RPC fallback otherwise
- `watch` → `gnn.cli.watcher.GNNWatcher()`
- `graph` → `gnn.dep_graph.render_graph_from_file()`
- `gui` → `gnn.gui.process_gui()` (lazy import; headless artifacts by default, interactive servers with `--interactive`)
- `mcp` → `gnn.mcp.initialize()` plus registry access (`list_available_tools`, `get_tool_info`), lazily imported

## References

- [SPEC.md](SPEC.md) — Module specification
- [AGENTS.md](AGENTS.md) — Agent documentation
- [Typed consumer contract](../../../docs/development/interop_api.md) — canonical imports, HTTP application selection and compatibility limits

## Parsing and rendering models with external tables

`gnn parse` and `gnn render` resolve `@file(...)` matrices relative to the
model. A parameter extraction error appears in the parse diagnostics and
returns exit 2. The partial result omits the incomplete POMDP. Rendering
checks the staged arrays against their declarations, including optional
tables. An invalid table stops the render.

With `gnn render -o model.py`, keep any generated `.npy` tables beside
`model.py` under their original names. The script verifies their hashes.
The script destination must be distinct from the model and its input tables,
including aliases. A conflicting output table also stops publication.
A plain file export removes its staging directory. With `--json`, the
returned `render_dir` also keeps the input snapshot, original artifact and
Step 11 receipt for review. Without `-o`, that directory is the result.

## Installed commands

A trusted Python distribution can provide an additional command. For example,
this declaration routes `gnn inspect-model demo.md --json` to a function in
the installed distribution.

```toml
[project.entry-points."gnn.cli"]
inspect-model = "my_reader.cli:main"
```

The function receives `["demo.md", "--json"]` and returns a process exit code
from 0 through 255. It owns its help, argument parsing and output, including any
JSON format. A leading `-v` or `--verbose` configures GNN logging. Options after
the command go directly to its provider, including a literal `--`. Use a
dedicated environment and install only providers whose code you trust.

`gnn --help` and `gnn capabilities --json` inspect package metadata without
importing providers. The latter lists available names in
`data.plugins["gnn.cli"]` and ambiguous or malformed declarations in
`data.plugins.unavailable_commands`. The optional `plugins` field is absent
when no command declarations are found. Built-in names are reserved. Names
start with a lowercase ASCII letter followed by lowercase letters, digits,
underscores or hyphens. Two distributions claiming one name disable it until
the conflict is resolved. Only explicit invocation loads provider code.

## Survey model and backend coverage

Use a new destination outside the input tree. The default covers the maintained
renderers. Lean is an execution-only bridge. The two experimental renderers
require explicit selection. For a trusted model directory, run from the repo root:

```sh
uv run --frozen --no-sync gnn survey input/gnn_files/discrete --frameworks jax,numpyro,pymdp --workers 2 --output-dir output/discrete-check
```

The command runs Steps 3, 5, 6, 11 and 12 through the pipeline, including its
security checks, runtime probes, worker limits, timeout and existing sandbox
configuration. It does not install backends or enable sandboxing. See
[backend admission](../../../docs/gnn/implementations/README.md#backend-admission).
Use trusted inputs. Each worker may initialize a separate scientific runtime.
Start with one on memory-limited machines. The default timeout is 3600 seconds.

- Use `--plan-only` to parse, type check, validate and render without executing the generated programs.
- Use `--read-run` on an existing pipeline root to review current artifacts without running models. This requires the original render paths, source identities and current-run inventories. Missing or altered inventoried files fail verification. This checks internal consistency, not authenticity of an untrusted run.
- Use `--json` for a command envelope with counts and report paths. A failed execution still produces a report when current render and execution receipts are available. Exit 1 indicates an error. Exit 2 indicates incomplete evidence, such as skipped execution, a plan without execution or an unavailable filter diagnostic. Declared unsupported pairs remain visible.

```sh
gnn survey input/gnn_files --plan-only --output-dir output/plan --frameworks pymdp,rxinfer,activeinference_jl,jax,discopy,pytorch,numpyro,stan,bnlearn,cpomdp,thrml,ngclearn
gnn survey output/discrete-check/pipeline --read-run --output-dir output/review --json
```

Open `report/index.html` offline, or `index.html` directly in the review directory.
The searchable matrix links each cell to trace plots, native cost conventions,
execution time, peak sampled child RSS when available, source and artifact digests,
and any refusal or error. The full pipeline log is in `pipeline.log`. Keep
`pipeline/12_execute_output` for per-script logs, full native arrays, detailed
execution summaries and environment diagnostics. See the
[analysis guide](../analysis/README.md#filter-diagnostics) for units and limitations.

### Recheck a Stan fit

With CmdStan and cmdstanpy already installed, run a trusted model directory
with an explicit profile. Each simultaneous Stan worker runs up to two chains
in parallel. Increase the timeout for large batches.

```sh
gnn survey input/gnn_files/continuous --frameworks stan --stan-profile diagnostic --stan-sampling-seed 74027 --workers 1 --output-dir output/stan-review
```

The sampling seed controls inference. The model's random seed still controls
simulation. Both flags require an explicit framework list containing `stan`
and a fresh run. See the [profile contract](../render/stan/README.md#sampling-profiles).
The dashboard shades pointwise intervals and shows ESS, R-hat, E-BFMI,
divergences and depth hits for accepted four-chain fits. Inspect native JSON
and logs for any failed fit. In `native.csv`, each metric retains its own
index and convention. A vector adds one row per zero-based component.

### Slow backend startup

A backend can take longer than 30 seconds to load its packages on a busy
machine or on its first invocation. A probe timeout records an inconclusive
check. Keep the old receipt and retry the affected frameworks separately.

```sh
gnn survey input/gnn_files/discrete --frameworks rxinfer,activeinference_jl --workers 2 --probe-timeout 180 --timeout 5400 --output-dir output/julia-review
```

The flag accepts 1 to 600 whole seconds and requires an execution. It sets
`GNN_FRAMEWORK_PROBE_TIMEOUT_SECONDS` in the survey child only. The
pipeline log records the requested budget. A tighter script or pipeline
deadline still limits the probe. This option does not install packages.
