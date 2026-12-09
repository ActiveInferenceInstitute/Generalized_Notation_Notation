# Render Module Specification

## Overview
Multi-framework rendering and code generation from GNN models.

## Components

### Framework Renderers
- `jax/jax_renderer.py` - JAX code generation
- `pymdp/pymdp_renderer.py` - PyMDP runner generation
- `discopy/translator.py` - DisCoPy translation
- `rxinfer/rxinfer_renderer.py` - Canonical RxInfer.jl renderer (genuine `@model` + `infer()`); the retired `toml_generator.py` emitter was deleted and its live helpers moved to `rxinfer/model_contracts.py` (the `rxinfer_toml` target is no longer supported)
- `stan/stan_renderer.py` - Stan program + cmdstanpy driver generation
- `pytorch/pytorch_renderer.py`, `numpyro/numpyro_renderer.py` - generator-backed continuous backends

### Core
- `generators.py` - Code generator utilities
- `processor.py` - Step 11 entry point
- `framework_registry.py` - Canonical framework inventory (`supports_continuous`, availability)

## Supported Frameworks
- `pymdp`, `rxinfer`, `activeinference_jl`, `jax`, `discopy`, `pytorch`, `numpyro`, `stan`, and `bnlearn`.

## Key Exports
```python
from gnn.render import process_render, JAXRenderer
```

The authoritative export surface is `src/gnn/render/__init__.py`.

The separately exported `generate_pymdp_code` generator renders a spec that
carries POMDP matrices (`initialparameterization` or
`structured_pomdp.matrices`) with the standalone pymdp 1.0.0 renderer, and
raises `ValueError` when A, B or D is missing. Only a spec without matrices
gets the built-in demonstration template, which retains its existing algorithms
and sanitized artifact prefixes. Its model/source display
text is serialized as Python literals in documentation, metadata and report
slots. This is source-generation compatibility, not execution readiness or
scientific equivalence with the canonical PyMDP 1.0 runner.

The separately exported `generate_discopy_code` likewise serializes model/source
display text in its generated docstring and analyzer metadata while retaining
the sanitized class identifier and existing analysis algorithms. It remains
distinct from `render_gnn_to_discopy`'s categorical diagram generation route.


---
## Documentation
- **[README](README.md)**: Module Overview
- **[AGENTS](AGENTS.md)**: Agentic Workflows
- **[SPEC](SPEC.md)**: Architectural Specification
- **[SKILL](SKILL.md)**: Capability API
