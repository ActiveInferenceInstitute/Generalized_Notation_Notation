# RxInfer inference project

The [parent guide](../AGENTS.md) owns execution and the full plotting
environment. This directory supplies the [optional Julia project](README.md)
for direct model calls. The loader includes the parent package's source.

* Generate both TOML files together with Julia Pkg in a separate copy of
  the full project. Keep all retained package identities fixed.
* Run the [native instructions](README.md#reproduce-the-native-checks)
  with a restricted load path. Check the full project in another process.
  Repeat the checks from an installed wheel and compare the manifests
  before and after both runs.
* Exercise the [graph checks](../../../../../tests/execute/test_julia_project_hygiene.py)
  and [distribution checks](../../../../../tests/scripts/test_check_distribution_artifacts.py)
  whenever the project changes. Preserve the [course fixtures](../../../../../docs/rxinfer/multiagent_trajectory_planning/README.md).
