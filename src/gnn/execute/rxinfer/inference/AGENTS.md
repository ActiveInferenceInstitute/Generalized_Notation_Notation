# RxInfer inference project

The [parent guide](../AGENTS.md) owns execution. This directory keeps a
[second Julia project](README.md) with the same packages for existing callers.
The loader includes the parent package's source.

* Resolve changes in the default project with Julia Pkg, then copy its
  dependencies and manifest here.
* Run the [native instructions](README.md#reproduce-the-native-checks)
  with a restricted load path. Check the default project in another process.
  Repeat the checks from an installed wheel and compare the manifests
  before and after both runs.
* Exercise the [graph checks](../../../../../tests/execute/test_julia_project_hygiene.py)
  and [distribution checks](../../../../../tests/scripts/test_check_distribution_artifacts.py)
  whenever the project changes. Preserve the [course fixtures](../../../../../docs/rxinfer/multiagent_trajectory_planning/README.md).
