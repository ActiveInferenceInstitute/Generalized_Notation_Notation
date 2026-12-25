# ActiveInference.jl Renderer — Technical Specification

**Version**: [pyproject.toml](../../../../pyproject.toml) (canonical)

## Purpose

Generates Julia code using the ActiveInference.jl package API.

## Code Generation

- Parses GNN model structure
- Embeds the canonical POMDP specification and builds the agent with `init_aif`
- Calls `infer_states!`, `infer_policies!` and `sample_action!` at each step
- Saves the state, observation, belief and action of the same step in each row

## Output

- Julia script files (`.jl`) only — no TOML sidecars

## Continuous models

Discrete POMDPs only (`supports_continuous: false` in `framework_registry.py`):
continuous linear-Gaussian specs report status `unsupported`.

## Template System

- Uses string template engine for Julia code generation
- Parameterized on model dimensions and structure

## Dependencies

Target: `julia >= 1.8`, `ActiveInference.jl >= 0.1.0`
