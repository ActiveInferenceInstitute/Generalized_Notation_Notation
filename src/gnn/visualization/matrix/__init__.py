"""Public API for the matrix package.

Re-exports model layouts, figures, legacy processing and parsing helpers.
"""

from typing import Any

from .compat import generate_matrix_visualizations, parse_matrix_data
from .layout import discrete_matrix_layout, plot_discrete_matrices
from .visualizer import MatrixVisualizer, process_matrix_visualization

__all__: list[Any] = [
    "MatrixVisualizer",
    "discrete_matrix_layout",
    "plot_discrete_matrices",
    "generate_matrix_visualizations",
    "parse_matrix_data",
    "process_matrix_visualization",
]
