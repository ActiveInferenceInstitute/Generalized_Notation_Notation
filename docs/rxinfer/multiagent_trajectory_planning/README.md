# Multi-agent Trajectory Planning with RxInfer.jl

This project demonstrates multi-agent trajectory planning using probabilistic inference with the RxInfer.jl framework. The approach allows multiple agents to navigate through environments with obstacles while avoiding collisions between agents.

> **⚠️ Retired TOML validation workflow.** This example was previously used
> as the baseline for the GNN-to-RxInfer **TOML** validation workflow, where a
> GNN-generated `config.toml` was substituted for a hand-written one as a
> drop-in replacement. That TOML-based approach is no longer supported. The canonical
> pipeline now renders genuine `@model` + `infer()` Julia scripts via
> `src/gnn/render/rxinfer/rxinfer_renderer.py` and executes them under the committed
> `Project.toml` + `Manifest.toml` environment in `src/gnn/execute/rxinfer/`
>(`julia --startup-file=no --project=src/gnn/execute/rxinfer <script>`,
> no runtime `Pkg.add`). This directory is retained as a standalone example.

## RxInfer 6 compatibility boundary

The [standalone project](Manifest.toml) locks RxInfer **6.4.0** with GraphPPL
**5** and ReactiveMP **7.2**. Both Halfspace definitions use
`@define_factor_node` / `@define_message_update_rule`, and nonlinear
approximations use `@algorithm`. The production environment's
[native checks](../../../src/gnn/execute/rxinfer/test_models.jl) verify the custom
rules directly. `test_model.jl` also checks finite native posteriors for four
agents and three timesteps. Run it from this directory with
`julia --startup-file=no --project=. test_model.jl`. This bounded check does not
qualify every experiment, visualization or modular entry point.
This standalone research example and its modular scripts
are separate from production GNN model execution; full trajectory/visualization
acceptance must be established independently. Run production GNN via the
[maintained integration guide](../README.md).

## Files

| File | Purpose |
| --- | --- |
| [run_experiment.jl](run_experiment.jl) | Plan one environment with one seed and save the data |
| [MultiAgentTrajectoryPlanning.jl](MultiAgentTrajectoryPlanning.jl) | Plan all three environments with seeds 42 and 123 |
| [TrajectoryPlanning.jl](TrajectoryPlanning.jl) | The scenes, the model, inference and data export used by both scripts |
| [plot_results.py](plot_results.py) | Draw the figures from saved data |
| [test_model.jl](test_model.jl) | Short native check of the model |
| [HalfspaceNode.jl](HalfspaceNode.jl) | The inequality factor, also used by the pipeline's native tests |
| [Project.toml](Project.toml), [Manifest.toml](Manifest.toml) | The locked Julia environment |
| [DOCUMENTATION.md](DOCUMENTATION.md) | Notes on the model |

`Environment.jl`, `Models.jl`, `DistanceFunctions.jl`, `InferenceModel.jl`,
`config_loader.jl` and `config.toml` are an unfinished split of
`TrajectoryPlanning.jl`. The scripts above do not use them, and `Models.jl` does
not load as written.

## Run it

Julia computes and saves the data. Python draws the figures, so the Julia
environment contains no plotting, Qt or FFmpeg package. Use Julia **1.13.5**,
the version selected by the [native workflow](../../../.github/workflows/rxinfer.yml),
and instantiate this directory's lock before running an experiment.

```bash
cd docs/rxinfer/multiagent_trajectory_planning
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. run_experiment.jl --env=door --seed=123 --output=results/door
```

- `--env` is `door`, `wall` or `combined` (default `combined`).
- `--seed` is an integer (default 42).
- `--output` is the folder for the data (default: a dated folder in `results/`).

Then draw the figures from the repository root:

```bash
uv run python docs/rxinfer/multiagent_trajectory_planning/plot_results.py \
  docs/rxinfer/multiagent_trajectory_planning/results/door
```

## Output

Each run folder holds:

- `paths.csv`, `controls.csv` and `uncertainties.csv`: one `agent,step,x,y` row
  per step. The uncertainties are variances.
- `obstacles.csv`: center x, center y, width, height.
- `agents.csv`: radius, start x, start y, target x, target y.
- `experiment_summary.txt`: path lengths and average controls.
- `figures/`: see [the figure guide](VISUALIZATION.md).

The free energy is not recorded during inference. The dated folders in
`results/` come from June 2025 and an earlier RxInfer release, so a new run does
not reproduce their paths exactly.

## Customization

### Environment Customization

To create custom environments, modify the environment definitions in `TrajectoryPlanning.jl`. Environments are defined as collections of rectangular obstacles:

```julia
custom_environment = Environment(obstacles = [
    Rectangle(center = (x1, y1), size = (width1, height1)),
    Rectangle(center = (x2, y2), size = (width2, height2)),
    # Add more obstacles as needed
])
```

### Agent Customization

To customize agents, modify the agent definitions:

```julia
custom_agents = [
    Agent(radius = r1, initial_position = (x1, y1), target_position = (tx1, ty1)),
    Agent(radius = r2, initial_position = (x2, y2), target_position = (tx2, ty2)),
    # Currently the model supports exactly 4 agents
]
```

## Model Parameters

The core planning model has several important parameters:

- **State space matrices**:
  - `A`: State transition matrix `[1 dt 0 0; 0 1 0 0; 0 0 1 dt; 0 0 0 1]`
  - `B`: Control input matrix `[0 0; dt 0; 0 0; 0 dt]`
  - `C`: Observation matrix `[1 0 0 0; 0 0 1 0]`

- **Inference parameters**:
  - `nr_steps`: Number of time steps (default: 40)
  - `nr_iterations`: Number of inference iterations (default: 350)
  - `γ`: Constraint parameter (default: 1)

These parameters can be adjusted in the `path_planning` function in `TrajectoryPlanning.jl`.

## Performance Notes

- The inference process can be computationally intensive, especially with complex environments.
- Increasing `nr_iterations` improves solution quality but increases computation time.
- The solution quality depends on the random initialization controlled by the seed parameter.


## Documents in this folder

- [Multi-agent Trajectory Planning Visualizations](VISUALIZATION.md)
