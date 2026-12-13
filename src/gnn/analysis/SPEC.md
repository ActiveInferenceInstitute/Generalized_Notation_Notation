# Analysis Module Specification

## Overview
Post-simulation analysis and metrics for GNN model execution.

## Components

### Core
- `processor.py` - Analysis processor
- `analyzer.py` - Main analyzer
- `post_simulation.py` - Post-simulation analysis (1337 lines)

### Continuous-time analysis

- `linear_diffusion.py` takes the drift and instantaneous covariance explicitly. The initial law is defined at the first sample. Only a Boolean mask can remove a channel.
- `LinearDiffusion.infer` returns filtered and smoothed means and covariances plus the summed log density of observed entries in nats. Times are strictly increasing. Measurement errors may be correlated within an epoch.
- `regular_spec` checks the sampled parameter block with the native continuous extractor. A passive diffusion can have a singular instantaneous noise covariance and still yield a full-rank sampled law.

## Analysis Types
- Belief trajectory analysis
- Action analysis
- Free energy plots
- Observation analysis
- GridWorld GIF animation and manifest generation for current PyMDP,
  RxInfer.jl, and ActiveInference.jl schemas

## Contracts
- `generate_animations` is the canonical Step 16 flag. The CLI enables
  animations by default and `--no-animations` sets `generate_animations=False`.
- Compatibility `no_animations` is accepted only as an inverse key when
  `generate_animations` is absent. Supplying conflicting values is a hard
  argument error.
- Empty or missing input directories return exit code `2` so the pipeline can
  report `SUCCESS_WITH_WARNINGS` instead of a false success or hard crash.

## Key Exports
```python
from gnn.analysis import process_analysis, analyze_execution_results
```


---
## Documentation
- **[README](README.md)**: Module Overview
- **[AGENTS](AGENTS.md)**: Agentic Workflows
- **[SPEC](SPEC.md)**: Architectural Specification
- **[SKILL](SKILL.md)**: Capability API
