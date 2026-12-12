# ActiveInference.jl Execution Module

This module provides comprehensive execution and analysis capabilities for ActiveInference.jl scripts generated from GNN specifications.

## Components

### Python Components
- `activeinference_runner.py` - Python wrapper for executing ActiveInference.jl scripts
- `__init__.py` - Module initialization and exports

### Julia Analysis Suite
- `activeinference_runner.jl` - Standalone examples with CSV traces
- `test_runner.jl` - Native checks on the standalone examples and locked project
- `adaptive_precision_attention.jl` - Adaptive precision and attention mechanisms
- `counterfactual_reasoning.jl` - Counterfactual reasoning analysis
- `export_enhancement.jl` - Export capabilities
- `integration_suite.jl` - Integration testing suite
- `setup_environment.jl` - Committed-environment instantiation + compat patch

## ActiveInference.jl Execution Pipeline

```mermaid
graph TD
    Scripts[ActiveInference.jl Scripts] --> Discover[Discover Scripts]
    Discover --> Validate[Validate Environment]
    
    Validate --> Setup[Setup Julia Environment]
    Setup --> Check[Check Dependencies]
    
    Check -->|Available| Execute[Execute Script]
    Check -->|Missing| Install[Install Packages]
    Install --> Execute
    
    Execute --> Analysis[Run Analysis Suite]
    Analysis --> Meta[Meta-Cognitive Analysis]
    Analysis --> Uncertainty[Uncertainty Quantification]
    Analysis --> Statistical[Statistical Analysis]
    
    Meta --> Report[Generate Reports]
    Uncertainty --> Report
    Statistical --> Report
    
    Report --> Summary[Analysis Summary]
```

## Features

- **Comprehensive Analysis**: Multiple analysis types (basic, comprehensive, all)
- **Julia Integration**: Seamless execution of Julia scripts from Python
- **Performance Monitoring**: Built-in performance tracking and reporting
- **Error Handling**: Robust error handling and reporting
- **Flexible Output**: Configurable output directories and analysis types

## Usage

The module is typically used through the main pipeline (`12_execute.py`) but can also be used directly:

```python
from gnn.execute.activeinference_jl import run_activeinference_analysis

success = run_activeinference_analysis(
    pipeline_output_dir="output/",
    recursive_search=True,
    verbose=True,
    analysis_type="comprehensive",
)
```

## Requirements

- Julia programming language
- ActiveInference.jl package
- Required Julia packages (see individual scripts for dependencies)

## Clean-start environment setup

The module pins a committed Julia environment (`Project.toml` + `Manifest.toml`
checked into this directory). On a fresh checkout the environment is not yet
instantiated (packages are not downloaded into the Julia depot). Two ways to
bring it up:

```bash
# 1) One-shot setup (instantiates the committed env, applies the
#    DistributionsAD/Julia-1.12 compat patch, and validates core packages):
julia --project=src/gnn/execute/activeinference_jl --startup-file=no \
    src/gnn/execute/activeinference_jl/setup_environment.jl

# 2) Or let the pipeline auto-setup do it: step 12 runs the same setup when
#    ``get_environment_status`` reports the environment needs setup.
```

Verify:

```bash
julia --project=src/gnn/execute/activeinference_jl --startup-file=no \
    -e 'using ActiveInference, Distributions, JSON, StatsBase; println("OK")'
```

**Julia 1.12 note.** `DistributionsAD` 0.6.58 (archived) uses an old
`@check_args` form that `Distributions >= 0.25.126` rejects, so `Project.toml`
pins `Distributions = "0.25.100 - 0.25.125"`. `setup_environment.jl`
patches the installed ReverseDiff ext file (chmod + rewrite) **before**
validation triggers precompilation, so the environment builds on a clean machine.

## Standalone examples

After setup, run these commands from the repository root.

```bash
project=src/gnn/execute/activeinference_jl
julia --startup-file=no --project="$project" "$project/activeinference_runner.jl" output/examples
julia --startup-file=no --project="$project" "$project/test_runner.jl"
```

The optional output parent defaults to the current directory. Each run creates
a fresh subdirectory and prints its path. The runner imports the installed
packages without changing dependencies. A failed example returns a nonzero
process status. The native test checks the project and manifest bytes, CSV
shapes and reported values.

The basic example samples the initial hidden state from D, observations from
A and the next state from the action-dependent column of B. Its trace records
the agent's estimated probability of state one. The learning example records
the entrywise L1 distance between the learned and true likelihood matrices
before and after each update. The error can increase. The planning example
sums the realized preference values over five actions per trial. Only the
corresponding example emits each metric. These CSVs are demonstration outputs
and are separate from Step 12's rendered model results.

### Comparing the binary filters

Read `data_traces/binary_filter_comparison.csv` alongside the original
four-column trace. At step $t$ the agent observes $o_t$ and estimates the
state. The sampled action $u_t$ then controls the transition to step $t+1$.
Both columns use that same observation and action history. Each filter
propagates its own posterior through the same transition matrix.

* `native_state_1` records the agent's actual estimate. In this binary,
  single-factor example ActiveInference.jl 0.1.2 initializes the factor
  uniformly and weights each log likelihood by one half. This gives an
  update proportional to the prior times the square root of the likelihood.
* `exact_state_1` uses the ordinary finite Bayes filter. Multiply the
  predictive probabilities by the likelihood row, normalize, record the
  first component, then multiply by the selected transition matrix. This
  calculation does not select actions or consume random draws.

For instance, given equal priors and observation one, the likelihood row
is $(0.8,0.2)$. The native state-one probability is $2/3$ and the exact
probability is $4/5$. The native test checks both trajectories using integer
odds at every step. Recheck the native update when changing the dependency
pin. This comparison applies only to the stated example and does not
estimate how a different policy would perform.

## Analysis Types

- **basic**: Simple simulation and basic analysis
- **comprehensive**: Extended analysis with planning and learning
- **all**: Complete analysis suite with all available tools 