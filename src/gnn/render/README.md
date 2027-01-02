# POMDP-Aware Render Module

This module provides **POMDP-aware code generation** for GNN models. It translates parsed GNN/POMDP specifications into executable simulation code for multiple frameworks including PyMDP, RxInfer.jl, ActiveInference.jl, JAX, DisCoPy, PyTorch, NumPyro, Stan, and bnlearn.

## Key Features

- **POMDP state space extraction**: extracts Active Inference matrices (A, B, C, D, E) and dimensions from GNN specs.
- **Canonical POMDP contract**: normalizes `A/B/C/D/E`, provenance, labels, and B tensor order before framework rendering.
- **Modular injection**: injects extracted state spaces into framework-specific renderers with validation checks.
- **Implementation-specific outputs**: organizes code under per-model/per-framework subfolders.
- **Structured summaries**: writes `render_processing_summary.json` and overview README content under the output directory.

## Public admission and discovery

Python, CLI, REST and MCP rendering validate backend options through
`admission.py` before code generation. Only consumed option keys are accepted;
booleans do not stand in for integers, numeric strings are rejected, and limits
must be finite and in range. Configured `render.backend_options` merge per key
with explicit options; explicit values win and unrelated configured keys remain.
Scientific/model-kind and allocation constraints remain with the native adapter.
Unsupported Gaussian/categorical or composed model semantics return explicit
refusals rather than substituting another model or uncertainty family.

Use `gnn capabilities --json` to inspect `data.framework_sets`. Step 11 and
`gnn render --framework` take names from `render`. Lean belongs to
`execution_only` and has no Step 11 renderer. The
[registry](framework_registry.py) describes code generation. A particular
model can still be refused, and running generated code requires a separate
runtime check.

| Interface | Selection | What to check |
|---|---|---|
| Step 11 or Python `process_render` | Directory of inputs and a preset or explicit names | [Current render receipts](#current-render-receipts) for each source and framework |
| MCP `process_render` | Directory and default preset | `success`, `skipped` and the receipt in `output_directory` |
| `gnn render` or MCP `render_gnn_to_format` | One file and one renderer (default `pymdp`) | The requested primary artifact. Without one, the CLI exits 1 and MCP reports `success: false`. |
| `POST /api/v1/render` | One repository-local file and a required framework | Check `artifact` on success. A completed render without a supported artifact returns HTTP 400. |
| Python `render_gnn_spec` or MCP `render_spec_to_format` | One spec or source file and one direct target | Python returns `(success, message, files)`. MCP returns `success`, `message` and `output_files` for the render result. Check `error` on invocation failure. |

The direct interface also accepts `jax_pomdp` and `discopy_combined`. Use
`rxinfer` for Julia output. The retired `rxinfer_toml` target is rejected.
DisCoPy `matrix_permutations` require the Step 11 interface. A direct Stan
render can return both a Python driver and a Stan program. The single-file
Step 11 MCP tool returns only the verified primary `.stan` artifact.

Migration from 4.0: replace coerced values with their declared types, remove
previously ignored option keys, and choose an explicit nonempty framework list.
Omitted framework selection retains the maintained default preset.

## POMDP Processing Pipeline

A likelihood with `a_tensor_order: action_observation_state` represents
a controlled sensor. A renderer that only accepts `A[observation, state]`
cannot use the whole table. The flat canonical conversion and PyMDP
likelihood adapter refuse this input with `unsupported-action-likelihood`.
If the experiment fixes an action in advance, supply its two-dimensional
slice and update the declarations explicitly. Marginalizing the action
can change the [predicted report](../../../docs/downstream/active-inference-power.md).

<!-- Selected renderers. See framework_registry.py for the full inventory. -->
```mermaid
graph TD
    GNN[GNN File] --> Extract[POMDP Extraction]
    Extract --> Check{Framework<br/>Compatible?}
    
    Check -->|Yes| Inject[Modular Injection]
    Check -->|No| Error[Validation Error]
    
    Inject --> PyMDP[PyMDP Renderer]
    Inject --> RxInfer[RxInfer.jl Renderer]
    Inject --> ActInf[ActiveInference.jl Renderer]
    Inject --> JAX[JAX Renderer]
    Inject --> DisCoPy[DisCoPy Renderer]
    
    PyMDP --> Code1[Python Code]
    RxInfer --> Code2[Julia Code]
    ActInf --> Code3[Julia Code]
    JAX --> Code4[Python Code]
    DisCoPy --> Code5[Python Code]
```

### Framework Rendering Architecture

<!-- Selected renderers. See framework_registry.py for the full inventory. -->

```mermaid
graph TB
    subgraph "Input Processing"
        GNNFile[GNN Specification]
        POMDPExtract[POMDP State Space Extraction]
        Validate[POMDP Validation]
    end
    
    subgraph "Framework Renderers"
        PyMDPRenderer[PyMDP Renderer]
        RxInferRenderer[RxInfer.jl Renderer]
        ActInfRenderer[ActiveInference.jl Renderer]
        JAXRenderer[JAX Renderer]
        DisCoPyRenderer[DisCoPy Renderer]
    end
    
    subgraph "Code Generation"
        PyMDPCode[Python Simulation Code]
        RxInferCode[Julia Code]
        ActInfCode[Julia Simulation Code]
        JAXCode[JAX Optimized Code]
        DisCoPyCode[DisCoPy Diagram Code]
    end
    
    subgraph "Output Organization"
        PyMDPOut[pymdp_gen/]
        RxInferOut[rxinfer/]
        ActInfOut[activeinference_jl/]
        JAXOut[jax/]
        DisCoPyOut[discopy/]
    end
    
    GNNFile --> POMDPExtract
    POMDPExtract --> Validate
    Validate --> PyMDPRenderer
    Validate --> RxInferRenderer
    Validate --> ActInfRenderer
    Validate --> JAXRenderer
    Validate --> DisCoPyRenderer
    
    PyMDPRenderer --> PyMDPCode
    RxInferRenderer --> RxInferCode
    ActInfRenderer --> ActInfCode
    JAXRenderer --> JAXCode
    DisCoPyRenderer --> DisCoPyCode
    
    PyMDPCode --> PyMDPOut
    RxInferCode --> RxInferOut
    ActInfCode --> ActInfOut
    JAXCode --> JAXOut
    DisCoPyCode --> DisCoPyOut
```

### Module Integration Flow

```mermaid
flowchart LR
    subgraph "Pipeline Step 11"
        Step11[11_render.py Orchestrator]
    end
    
    subgraph "Render Module"
        Processor[processor/pipeline.py]
        POMDPProc[pomdp_processor/]
        Contract[pomdp_contract.py]
        Generators[generators.py]
    end
    
    subgraph "Framework Renderers"
        PyMDP[pymdp/]
        RxInfer[rxinfer/]
        ActInf[activeinference_jl/]
        JAX[jax/]
        DisCoPy[discopy/]
    end
    
    subgraph "Downstream Step"
        Step12[Step 12: Execute]
    end
    
    Step11 --> Processor
    Processor --> POMDPProc
    POMDPProc --> Contract
    Processor --> Generators
    
    POMDPProc --> PyMDP
    POMDPProc --> RxInfer
    POMDPProc --> ActInf
    POMDPProc --> JAX
    POMDPProc --> DisCoPy
    
    PyMDP -->|Generated Code| Step12
    RxInfer -->|Generated Code| Step12
    ActInf -->|Generated Code| Step12
    JAX -->|Generated Code| Step12
    DisCoPy -->|Generated Code| Step12
```

## Module Structure

```
src/gnn/render/
├── __init__.py                    # Module initialization and exports
├── README.md                      # This documentation
├── mcp.py                         # Model Context Protocol integration
├── framework_registry.py          # Canonical framework inventory + availability
├── kind_refusals.py               # Model kinds bnlearn and THRML refuse beyond their dimensions
├── contracts.py                   # Framework output contract checks for rendered code
├── render.py                      # Standalone CLI renderer entry point
├── health.py                      # Renderer importability health check
├── processor/                     # Step 11 entry point, direct rendering and receipts
├── pomdp_contract.py              # Canonical POMDP matrix contract
├── pomdp_processor/               # POMDP state space injection into renderers
├── pomdp_math.py                  # Factored-POMDP math helpers
├── matrix_utils.py                # Shared ABCD shape validation
├── multi_agent_common.py          # Shared multi-agent detection helpers
├── continuous_common.py           # Model-kind routing and script literals; re-exports gnn.extract.continuous_spec
├── continuous_script.py           # Continuous (LGSSM) script generation
├── naming.py                      # Shared output naming + atomic writes
├── spec_matrices.py               # Shared discrete matrix extraction/literals
├── generators.py                  # Standalone generators (bnlearn, discopy, pre-package pymdp)
├── pymdp_template.py              # PyMDP template definitions
├── visualization_suite.py         # Data export + visualization suite
├── pymdp/                         # PyMDP code generation
│   ├── __init__.py               # PyMDP module initialization
│   ├── pymdp_renderer.py         # PyMDP renderer
│   └── pymdp_templates.py        # PyMDP code templates
├── rxinfer/                       # RxInfer.jl code generation
│   ├── __init__.py               # RxInfer module initialization
│   ├── rxinfer_renderer.py       # Canonical renderer — genuine @model + infer()
│   ├── gnn_parser.py             # GNN parser for RxInfer
│   └── model_contracts.py        # Matrix parsers, topology config, fail-closed validation
├── activeinference_jl/            # ActiveInference.jl code generation
│   ├── __init__.py               # ActiveInference.jl module initialization
│   └── activeinference_renderer.py # ActiveInference.jl renderer
├── jax/                           # JAX code generation
│   ├── __init__.py               # JAX module initialization
│   ├── jax_renderer.py           # JAX renderer
│   └── templates/                 # JAX code templates
│       ├── __init__.py           # Templates initialization
│       ├── combined_template.py   # Combined JAX template
│       ├── general_template.py    # General JAX template
│       └── pomdp_template.py     # POMDP JAX template
├── pytorch/                       # PyTorch code generation
│   └── pytorch_renderer.py       # PyTorch renderer
├── numpyro/                       # NumPyro code generation
│   └── numpyro_renderer.py       # NumPyro renderer
├── stan/                          # Stan code generation
│   └── stan_renderer.py          # Stan renderer (program + cmdstanpy driver)
└── discopy/                       # DisCoPy code generation
    ├── __init__.py               # DisCoPy module initialization
    ├── discopy_renderer.py       # DisCoPy renderer
    ├── translator.py              # GNN to DisCoPy translator
```

## Module exports

`gnn.render.__all__` (from `src/gnn/render/__init__.py`). The package is lazy
(PEP 562): importing `gnn.render` loads no renderer and no NumPy, and each
name below imports only its owning submodule on first use. The inventory
leaves `framework_registry.py` and `admission.py` import without the render
stack.

- Core: `process_render`, `render_gnn_spec`, `get_available_renderers`, `get_module_info`
- Generators: `generate_pymdp_code`, `generate_rxinfer_code`, `generate_activeinference_jl_code`, `generate_discopy_code`
- Per-framework renders: `render_gnn_to_pymdp`, `render_gnn_to_rxinfer`, `render_gnn_to_discopy`, `render_gnn_to_activeinference_jl`, `render_gnn_to_pytorch`, `render_gnn_to_numpyro`, `render_stan`
- Renderer classes: `PyMDPRenderer`, `JAXRenderer`
- POMDP processing: `POMDPRenderProcessor`, `process_pomdp_for_frameworks`
- Utilities: `get_supported_frameworks`, `validate_render`

## Core Components

<a id="step-11-entrypoint-processorpy"></a>

### Step 11 entrypoint

The pipeline calls:

- `render.process_render(target_dir, output_dir, verbose=False, frameworks=None, strict_validation=True, strict_framework_success=False, **kwargs) -> bool | int`

For POMDP targets, `render_gnn_spec(..., "pymdp" | "rxinfer" | "activeinference_jl", ...)` uses the same canonical renderers as Step 11. The shared contract is `canonical_pomdp_v1`, with B stored as `(next_state, previous_state, action)`.

For POMDP inputs, [selection](processor/receipts.py) and
[dispatch](pomdp_processor/_flow.py) work together.

- Omitting `frameworks`, passing `None` or choosing `"all"` selects the maintained
  default. Experimental `cpomdp` and `thrml` require explicit names.
- `"lite"` selects PyMDP, JAX, DisCoPy and bnlearn. Both presets use the
  [aggregate policy](processor/parsing.py) unless strict checking is enabled.
- A nonempty list or comma-separated string of distinct renderer names
  preserves order and enables strict checking. Empty, repeated and unknown
  names fail selection. Use `--strict-framework-success` on the numbered
  script or `strict_framework_success=True` in Python to make a preset strict.

Strict checking requires every file and every attempted render to succeed.
Unsupported pairs do not count as attempts. With attempts, the ordinary
preset policy can pass when at least 80% of attempts succeed or at least one
file succeeds. With no attempts, all files must succeed. If no files are
selected, the step returns `2` (skipped). A refused Step 3 handoff fails the step.
Check [each pair](#current-render-receipts) even on exit 0.

### Framework backends

Backend-specific renderers live under:

- `src/gnn/render/pymdp/`
- `src/gnn/render/rxinfer/`
- `src/gnn/render/activeinference_jl/`
- `src/gnn/render/jax/`
- `src/gnn/render/discopy/`
- additional maintained backends: `src/gnn/render/pytorch/`, `src/gnn/render/numpyro/`, `src/gnn/render/stan/` (runnable HMM / LGSSM programs plus cmdstanpy drivers), and generator-backed `bnlearn` (executed by `src/gnn/execute/bnlearn/`; skips without its runtime)
- `src/gnn/render/ngclearn/` — codegen-only 4th Python backend of the shared continuous generator (`render/continuous_script.py`); run-time extra `ngclearn`, py3.12 marker-gated

### Model kinds

`render.pomdp_contract.detect_model_kinds` preserves the full kind set. It is
re-exported from the stdlib-only leaf `gnn.extract.model_kinds`, which owns the
taxonomy, so non-render consumers classify models without NumPy.
`detect_model_kind` gives its precedence winner. The
[syntax guide](../../../docs/gnn/gnn_syntax.md#model-kind-detection)
defines the typed fields that determine classification. The
[backend admission guide](../../../docs/gnn/implementations/README.md#backend-admission)
covers which renderers accept specific state spaces, compositions, and
execution contracts.

Categorical routes use the shared `A/B/C/D[/E]` contract or a named
execution contract. Single-block linear-Gaussian models use
`gnn.extract.continuous_spec` for validation, re-exported unchanged by
`continuous_common.py`. `continuous_script.py` emits
JAX, NumPyro, PyTorch and ngc-learn scripts, while Stan and RxInfer.jl
have their own continuous generators.

`STRUCTURAL` specs (issue #111) declare boundary structure only — a
Markov-blanket wrapper with neither discrete `A/B/C/D[/E]` nor continuous
`F/H/Q/R` parameterization. They are render-only / informational: every
framework reports `{"unsupported": true, "status": "unsupported"}` with the
`structural-spec: no renderable form` reason, counted under
`unsupported_framework_renderings` — never rendered, never a failure. In
`render_gnn_spec`, targets that canonicalise to a discrete parameterization
(`pymdp`, `rxinfer`, `activeinference_jl`, `pytorch`, `numpyro`,
`jax`/`jax_pomdp`) reject a wrapper with the same `structural-spec` message
instead of attempting a discrete render; graph-backed targets (`bnlearn`,
`stan`, `discopy`) render the declared structure legitimately and are not
gated.

Composed continuous models require a backend route that preserves the
declared composition. JAX admits independent per-factor blocks.
JAX and RxInfer admit explicitly independent Gaussian agents with per-agent
blocks and the [two-agent joint filter](../../../input/gnn_files/continuous/joint_gaussian_agents.md)
with fixed observations and controls and full posterior cross-covariance.
A shared flat Gaussian block with `nr_agents > 1`
and mixed categorical/Gaussian parameters both receive
`unsupported-composition`. These receipts are reported under
`unsupported_framework_renderings`.

The [capability manifest](../../../docs/development/interop_api.md#capability-manifest)
filters frameworks by model kind. For example, `gnn capabilities --kinds flat --json`
includes THRML. Consider a two-state switch with two actions and two
indicator readings. Use initial state prior `D = [0.6, 0.4]`, action prior
`E = [0.55, 0.45]` and log preferences `C = [0, 0.75]`. The two transition
matrices, each indexed by next state then previous state, are
`[[0.87, 0.28], [0.13, 0.72]]` and `[[0.32, 0.14], [0.68, 0.86]]`.

| Likelihood A, indexed by reading then state | Model kind | Step 11 with `--frameworks thrml` |
|---|---|---|
| `[[0.9, 0.15], [0.1, 0.85]]` | `flat` | Generates a THRML script |
| `[[1, 0], [0, 1]]` | `flat` | Reports `unsupported-thrml:` for structural zeros |

Both matrices have unit column sums. The [THRML adapter](thrml/adapter.py)
also requires positive support. The kind query cannot check that condition.

`RENDER_REFUSED_MODEL_KINDS` in the standard-library leaf `kind_refusals.py`
lists the model kinds a renderer refuses beyond its declared dimensions: bnlearn admits only flat and
factored models, and THRML refuses continuous, hybrid, nonstationary,
hierarchical, learning and structural models. Both renderers read the table
when they refuse, and `gnn.capabilities` reads it to report admission.

## Usage Examples

### Basic Code Generation

```python
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from gnn.render import find_render_artifact, process_render, render_processing_succeeded

with TemporaryDirectory() as tmp:
    inputs = Path(tmp) / "inputs"
    inputs.mkdir()
    copyfile("input/gnn_files/discrete/two_state_bistable.md", inputs / "model.md")
    output = Path(tmp) / "render"
    result = process_render(inputs, output, frameworks=["pymdp"])
    if render_processing_succeeded(result):
        artifact = find_render_artifact(output, "pymdp", require_current=True)
        print(artifact if artifact else "No verified PyMDP artifact")
    else:
        print("Skipped" if result == 2 else "Render failed")
```

### Framework-Specific Rendering

```python
from pathlib import Path
from gnn import parse_gnn_file, render_gnn_spec

parsed_spec = parse_gnn_file(Path("input/gnn_files/discrete/two_state_bistable.md"))
success, msg, artifacts = render_gnn_spec(
    gnn_spec=parsed_spec,
    target="pymdp",
    output_directory=Path("output/11_render_output/single/pymdp"),
)
print(success, msg, artifacts)
```

### Multi-Framework Generation

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from gnn.render import process_render

frameworks = ["pymdp", "jax"]
with TemporaryDirectory() as tmp:
    output = Path(tmp)
    result = process_render(Path("input/gnn_files/basics"), output, frameworks=frameworks)
    print("Step 11 result", result)
    receipt = output / "render_processing_summary.json"
    if not receipt.exists():
        raise RuntimeError("No current render receipt")
    summary = json.loads(receipt.read_text())
    for source, record in summary["file_results"].items():
        for name in frameworks:
            pair = record.get("framework_results", {}).get(name)
            if not pair:
                print(source, name, record.get("error") or "No result")
            elif pair.get("unsupported"):
                print(source, name, "Refused", pair["message"])
            elif not pair["success"]:
                print(source, name, "Failed", pair["message"])
            else:
                print(source, name, pair["output_files"])
```

The loop reports each pair even when the overall result is `False`.
Check [artifact identities](#current-render-receipts) before using a listed file.

## Rendering Pipeline

Rendering is driven by:

- extraction (`gnn.extract.pomdp_extractor`; renderers consume `pomdp_space.matrices` as extracted)
- per-framework rendering (`render.pomdp_processor.POMDPRenderProcessor`)
- structured summaries (`render_processing_summary.json` and per-framework README files)

## Integration with Pipeline

### Pipeline Step 11: Code Rendering

`src/gnn/11_render.py` is a thin orchestrator that calls `render.process_render(...)`.

### Output Structure

The numbered script creates `11_render_output` under `--output-dir`.
Python `process_render` writes directly to its `output_dir`. A successful
two-framework POMDP render can produce this tree.

```text
11_render_output/
├── README.md
├── render_processing_summary.json
└── [model_stem]/
    ├── processing_summary.json
    ├── pymdp/
    │   ├── README.md
    │   └── [model_name]_pymdp.py
    └── jax/
        ├── README.md
        └── [model_name]_jax.py
```

Use [the current receipt](#current-render-receipts) to locate files.
A directory or README can exist without a successful render.

## POMDP Processing Features

### POMDP State Space Extraction (`gnn.extract.pomdp_extractor`)

The system automatically extracts Active Inference structures from GNN specifications:

**Extracted Components:**

- **A Matrix**: Likelihood mapping P(o|s) - observations given states
- **B Matrix**: Transition dynamics P(s'|s,a) - next states given current states and actions
- **C Vector**: Preferences over observations (log-probabilities)
- **D Vector**: Prior beliefs over initial hidden states
- **E Vector**: Policy priors (habits) over actions

**State Space Variables:**

- Hidden states, observations, actions with dimensions and types
- Connections and relationships between variables
- Ontology mappings to Active Inference concepts

**Example POMDP Extraction:**

```python
from gnn.extract.pomdp_extractor import extract_pomdp_from_file

# Extract POMDP from GNN file
pomdp_space = extract_pomdp_from_file("input/gnn_files/discrete/actinf_pomdp_agent.md")

print(f"Model: {pomdp_space.model_name}")
print(f"States: {pomdp_space.num_states}")
print(f"Observations: {pomdp_space.num_observations}")
print(f"Actions: {pomdp_space.num_actions}")
print(f"State factors: {pomdp_space.state_factors}")
print(f"Observation modalities: {pomdp_space.observation_modalities}")
print(f"Matrix provenance: {pomdp_space.matrix_provenance}")
```

<a id="modular-injection-system-pomdp_processorpy"></a>

### Modular Injection System (`pomdp_processor/`)

The processor validates POMDP compatibility and injects state spaces into framework renderers:

**Compatibility Validation:**

- Checks required matrices are present for each framework
- Validates matrix dimensions and consistency
- Warns about framework limitations (e.g., multi-modality support)

**Framework-Specific Processing:**

```python
from gnn.render.pomdp_processor import process_pomdp_for_frameworks

# Process the three named frameworks
results = process_pomdp_for_frameworks(
    pomdp_space=pomdp_space,
    output_dir="output/11_render_output/",
    frameworks=["pymdp", "activeinference_jl", "rxinfer"],
    strict_validation=True,
)

for framework, result in results["framework_results"].items():
    status = "rendered" if result["success"] else result.get("status", "failed")
    print(framework, status, result["message"])
```

### Structured Documentation Generation

Each framework rendering includes:

- **Model Information**: Extracted from GNN annotations
- **POMDP Dimensions**: States, observations, actions
- **Active Inference Matrices**: Available matrices with dimensions
- **Generated Files**: List of created simulation scripts
- **Usage Instructions**: Framework-specific execution guidance
- **Warnings**: Any compatibility or processing issues

## Framework Features

### PyMDP Framework

- **Purpose**: Python-based Active Inference simulation
- **Strengths**: Easy to use, comprehensive documentation
- **Use Cases**: Research, prototyping, education
- **Integration**: NumPy, SciPy, Matplotlib

### RxInfer.jl Framework

- **Purpose**: Julia-based probabilistic programming
- **Strengths**: High performance, type safety
- **Use Cases**: Advanced research, high-performance computing
- **Integration**: Julia ecosystem, ReactiveMP

### ActiveInference.jl Framework

- **Purpose**: Julia-based Active Inference implementation
- **Strengths**: Native Julia, high performance
- **Use Cases**: Research, advanced simulations
- **Integration**: Julia ecosystem, optimization

### JAX Framework

- **Purpose**: High-performance numerical computing
- **Strengths**: GPU acceleration, automatic differentiation
- **Use Cases**: Research, custom algorithms
- **Integration**: NumPy, TensorFlow, optimization

### DisCoPy Framework

- **Purpose**: Categorical quantum computing
- **Strengths**: Diagrammatic reasoning, quantum algorithms
- **Use Cases**: Quantum computing, categorical methods
- **Integration**: TensorFlow, quantum libraries

## Configuration Options

### Rendering Settings

Choose Step 11 frameworks using the [selection rules](#step-11-entrypoint).
For one source, `gnn render --framework pymdp` requests one renderer.
For a parsed specification, pass one direct target to `render_gnn_spec`.

### Framework-Specific Settings

Check [`render_options_inventory()`](admission.py) before setting
`backend_options` on `process_render`. Pass `spec_targets=True` for the
options accepted by `render_gnn_spec`. See the
[validated options example](AGENTS.md#custom-framework-options).

## Error Handling

### Rendering Failures

Check for an invalid selection or invalid options first. These can fail
before a new receipt exists. Use a fresh output directory for independent
calls. For a completed run, read the [per-source results](#current-render-receipts).

### Framework Issues

Keep the requested framework and its refusal reason together. A different
renderer can support different model semantics. To diagnose one pair,
isolate its input in a directory and request the renderer by name.

### Template Issues

For a failed attempt, inspect the pair's `message` and the renderer log.
Test emitted code separately under the corresponding execution profile.

## Performance Optimization

### Code Generation Optimization

- **Template Caching**: Cache rendered templates
- **Parallel Generation**: Parallel code generation
- **Incremental Generation**: Incremental code updates
- **Optimized Algorithms**: Optimize generation algorithms

### Framework Optimization

- **Framework Selection**: Optimize framework selection
- **Code Optimization**: Optimize generated code
- **Memory Management**: Optimize memory usage
- **Performance Monitoring**: Monitor generation performance

### Validation Optimization

- **Validation Caching**: Cache validation results
- **Parallel Validation**: Parallel code validation
- **Incremental Validation**: Incremental validation updates
- **Optimized Validation**: Optimize validation algorithms

## Testing and Validation

### Unit Tests

The [argument tests](../../../tests/utils/test_argument_and_dependency_contracts.py)
compare renderer and executor help with the framework inventories.

### Integration Tests

The [entrypoint tests](../../../tests/render/test_render_entrypoint_admission_410.py)
cover selections, typed refusals and current artifacts. The
[receipt tests](../../../tests/render/test_render_receipt_reliability.py)
check retries and removed inputs.

### Framework Tests

Use the [renderer test guide](../../../tests/render/README.md) to select the
required runtime and profile for a backend.

## Dependencies

### Required Dependencies

- Standard library + `numpy` (used in render processors and matrix normalization)

This module uses Python string templates and code-generation helpers; it does not rely on Jinja2.

### Optional Dependencies

- **black**: Code formatting for Python
- **julia**: Julia language support
- **jax**: JAX framework support
- **discopy**: DisCoPy framework support

## Performance

Performance and success metrics are tracked by the pipeline summaries and per-step logs. Avoid hard-coded numeric claims in docs unless sourced from current benchmark outputs.

## Troubleshooting

### Common Issues

#### 1. Framework Compatibility

```
Error: Framework not supported for model type
Solution: Use compatible framework or adjust model structure
```

#### 2. Template Issues

```
Error: Template rendering failed - invalid syntax
Solution: Check template syntax or use default template
```

#### 3. Code Generation Issues

```
Error: Code generation failed - invalid model structure
Solution: Validate model structure or use simpler framework
```

#### 4. Performance Issues

```
Error: Code generation taking too long
Solution: Optimize model complexity or use faster framework
```

### Debug Mode

```python
from pathlib import Path
from gnn.render import process_render

process_render(Path("input/gnn_files"), Path("output/11_render_output"), verbose=True)
```

## Future Enhancements

### Planned Features

- **Additional Frameworks**: Support for more simulation frameworks
- **Custom Templates**: User-defined code templates
- **Real-time Rendering**: Live code generation during development
- **Advanced Optimization**: Advanced code optimization techniques

### Performance Improvements

- **Parallel Generation**: Multi-core code generation
- **Incremental Updates**: Incremental code updates
- **Advanced Caching**: Advanced caching strategies
- **Machine Learning**: ML-based code generation

## Summary

The Render module provides POMDP-aware code generation for multiple frameworks and writes structured outputs intended for execution (Step 12) and downstream analysis/reporting steps.

## License and Citation

This module is part of the GeneralizedNotationNotation project. See the main repository for license and citation information.

## References

- Project overview: ../../../README.md
- Comprehensive docs: ../../../DOCS.md
- Architecture guide: ../../../ARCHITECTURE.md
- Pipeline details: ../../../docs/pipeline/README.md


---
## Documentation
- **[README](README.md)**: Module Overview
- **[AGENTS](AGENTS.md)**: Agentic Workflows
- **[SPEC](SPEC.md)**: Architectural Specification
- **[SKILL](SKILL.md)**: Capability API


### Current render receipts

Use `render_processing_succeeded(result)` to check the step policy in
Python. An integer `2` means skipped and is truthy. A Boolean `False`
means failure even though it compares equal to the integer exit code `0`.
For POMDP renders, start with `file_results` in the current `render_processing_summary.json`.
Match the input source and its `source_identity`, then look up the requested
name in that record's `framework_results`. A missing entry gives no evidence
of a render. Check the file's `error` and any `handoff_refused` flag first.

| Pair result | Meaning and next check |
|---|---|
| `unsupported` is true | The renderer refused the model. Read `message` for the reason. The pair appears in `unsupported_framework_renderings` and contributes to coverage's denominator. |
| `success` is false without a refusal | An attempt failed. Inspect `failed_framework_renderings` and the pair's message. Successful siblings can still have usable output. |
| `success` is true | Check `output_files` against `artifact_identities` for this source and framework before using the files. |

`framework_success_rate` uses attempts. `framework_coverage_rate` includes
refusals as well. Both are percentages. Compare the recorded pairs with
the pairs you requested, since file-level errors can leave the list empty.

For example, strict Step 11 on a linear-Gaussian model with only PyMDP
can exit 0 with one successful file, zero attempts, one
`unsupported-continuous-state:` refusal and no artifact. If JAX renders
that model alongside the refusal, success is 100% of attempts and coverage
is 50%. Step 12 can run that one JAX script successfully while retaining the
PyMDP refusal in `unsupported_render_receipts` in `execution_summary.json`.

For one source, use `find_render_artifact(output, framework, require_current=True)`
after the call. It checks the receipt's successful pair, path containment,
file type, allowed suffix and SHA-256 digest. It returns `None` without a
verified match. The default historical lookup can find older files. The
helper returns the first match for a framework. To select a source in a
batch or check every recorded output, [verify one render](#verify-one-render).

Each publication of `render_processing_summary.json` replaces the current
input scope and recomputes counts from its file records. Source and generated
artifact identities contain resolved paths and SHA-256 content digests.
`receipt_identity` records the run ID and configuration digest. Readable prior
receipts are archived under `history/render-<digest>.json` before atomic
publication of the replacement. A document with duplicate keys or invalid
encoding supplies no records to the new summary.

Pass the same `run_id` keyword or `GNN_RUN_ID` environment value to all folder
invocations belonging to one run. Only versioned, same-run, same-configuration
records whose source and artifact bytes still match can be carried forward.
Standalone calls without an explicit run ID get a fresh ID. Retrying a scope
replaces its records, including removed inputs. History never contributes to
current counts.

If two sources shared a model directory or an output file, removing one
cannot establish who produced the remaining bytes. Step 11 drops all such
prior records before merging a retry. For portability it compares directory
stems and output claims using Unicode NFC normalization and case folding,
even on volumes that distinguish those names. The recorded paths keep their
original spelling. Render the surviving source again to
obtain fresh evidence. An unrelated source with its own outputs can still
carry forward. A file-level failure contributes to the file counts without
creating any framework result.

The framework registry exposes `supports_execution`; bnlearn's is true since
`src/gnn/execute/bnlearn/` (Step 12 runs its programs through the shared
script path, skipping with an install hint when the `bnlearn` extra is
absent).

`render_gnn_spec` accepts structured parser mappings and
`GNNInternalRepresentation` objects as well as canonical POMDP mappings.
Singleton-row or singleton-column `C`, `D`, and `E` vectors are flattened before
canonical dimension inference; this preserves the two-state/two-policy shape
of the accepted FepLean symmetric Boolean bridge fixture.

#### Verify one render

`receipt_schema("render_processing_summary")` in
`gnn.pipeline.receipt_schemas` loads the Draft 2020-12 schema for
`render_processing_summary.json`. Its marker is
`gnn.render_processing_summary/v1`. Schema validation checks the document's
shape. Use `verify_render_pair` to check an original source and the files
that Step 11 recorded for one framework.

For example, a standalone call to `process_render` with
`frameworks=["bnlearn", "thrml"]`, an explicit `run_id` and otherwise default
options enables strict framework success. A consumer can supply that
configuration independently of the receipt.

```python
from gnn.pipeline.receipt_schemas import render_config_sha256, verify_render_pair


def read_switch(render_dir, source, run_id, receipt_sha256=None):
    config = {
        "frameworks": ["bnlearn", "thrml"],
        "strict_validation": True,
        "strict_framework_success": True,
        "verbose": False,
        "pomdp_processing_available": True,
        "options": {},
    }
    return verify_render_pair(
        render_dir,
        source=source,
        framework="thrml",
        run_id=run_id,
        config_sha256=render_config_sha256(config),
        receipt_sha256=receipt_sha256,
    )
```

Pass `Path` objects for the Step 11 output directory and the original source.
Use the producer's working directory for relative outputs. For a staged
run retain the selected input copies and use the actual effective options,
including any backend options. The writer sorts explicit framework names
and records the maintained default preset as `"all"`.

Standalone Step 3 may disambiguate duplicate source names across a larger
input tree. Step 11 can render a single folder using the original filename.
The reader checks the parser's suffix against its recorded relative path.
In a staged run the parser must use the selected model's exact artifact stem.

The result includes `status`, `message` and an ordered tuple of `output_files`.
`rendered` means all recorded outputs verified, including both Stan files
when selected. `unsupported` and `failed` have empty tuples. Missing pairs,
file errors, refused handoffs, ambiguous ownership, unversioned summaries
and incomplete evidence raise `ValueError`. Older summaries remain readable
for inspection. Rerender to obtain versioned evidence.

The reader checks the file verdict against the framework attempts, even
when the summary totals agree with that verdict. A file cannot succeed if
every attempt failed, or fail if every framework rendered. Partial results
and refusals depend on the renderer's policy. Read each pair's status to
decide whether to use its files. A scoped retry drops contradictory file
records while keeping unrelated records that still verify.

Without `receipt_sha256` the reader trusts the producer's inventory. To
detect a rewritten inventory, supply the digest of the original summary's
raw bytes from [independent run evidence](../../../docs/development/durable-runs.md).
Computing it from the summary under review cannot establish that guarantee.

A pin identifies a published snapshot. An attempt that aborts before
publication can leave a previous summary and its files intact. A partial
render can publish a summary even when `process_render` returns `False`.
To check a specific attempt, require the summary's entry in **that attempt's**
changed-artifact inventory and use its digest. Reusing a run ID or an old
pin cannot establish a new publication.

If the time of creation matters, also check each output against that
inventory. For example, PyMDP can report a metadata file already present
beside the script. Verification checks its recorded bytes. It does not date
the file, run the program or establish backend availability. Step 12 keeps
its own executable-file selection, including only the driver for Stan.

### Public continuous-model dispatch

`render_gnn_spec` routes continuous linear-Gaussian models to the JAX,
NumPyro, PyTorch, RxInfer, and Stan continuous renderers before categorical
A/B/C/D validation. Unsupported continuous targets return a failed result.
Stan returns both the program and Python driver; RxInfer returns the script
and any execution metadata. The public regression suite exercises all five
routes and a three-step JAX prediction/update with an independent scalar
posterior recurrence. This numerical test is separate from formal evidence.
