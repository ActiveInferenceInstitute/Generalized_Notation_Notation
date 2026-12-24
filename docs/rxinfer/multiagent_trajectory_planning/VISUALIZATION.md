# Trajectory planning figures

[plot_results.py](plot_results.py) reads the data saved by the Julia scripts and
draws these files in a `figures` folder beside the data. The
[README](README.md#run-it) shows the commands.

| File | What it shows |
| --- | --- |
| `paths.png` | Mean path of each agent. Shaded circles mark two standard deviations at every fifth step, taken from the larger of the x and y variances |
| `control_magnitudes.png` | Length of each agent's mean control vector at each step |
| `obstacle_distance.png` | The soft-minimum distance to the obstacles that the model uses. It is negative inside an obstacle |
| `paths.gif` | Agents at their true radius moving toward their faded targets |
| `controls.gif` | Mean control vectors, enlarged by the factor in the title |

Results saved before December 2026 have no `obstacles.csv` or `agents.csv`. The
script still draws their paths and controls, without the obstacles and with a
fixed agent size.
