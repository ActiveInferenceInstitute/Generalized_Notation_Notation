"""The frozen allowlist of upward aliases out of ``gnn.utils``.

``test_dependency_direction.py`` excludes these alias edges when it measures
reciprocal package pairs: an alias only re-exports objects that moved up.
"""

from __future__ import annotations

#: Upward alias modules: the only core modules that import a runtime
#: package. Each re-exports objects whose implementation moved to
#: ``gnn.pipeline`` because it reads the pipeline step registry, and holds no
#: logic. ``src/gnn/main.py`` (an FEP custody contract file) imports the step
#: dependency and validator paths, and the frozen ``gnn.utils`` export surface
#: names the template and validator. The mapping may only shrink: delete a
#: row when its alias goes.
UPWARD_ALIASES: dict[str, str] = {
    "gnn.utils.pipeline_orchestration.pipeline_step_dependencies": (
        "gnn.pipeline.step_dependencies"
    ),
    "gnn.utils.pipeline_orchestration.pipeline_template": "gnn.pipeline.step_script",
    "gnn.utils.pipeline_orchestration.pipeline_validator": (
        "gnn.pipeline.step_prerequisites"
    ),
}
