# Active Inference Skills for Generalized_Notation_Notation

Use this portable bundle to choose a procedure and record what its result supports.

| Skill | Observable output | Role |
| --- | --- | --- |
| [Check a Bayes normalizer](aii-check-bayes-normalizer/SKILL.md) | Prior predictive cue probability and a posterior over the same ordered states | Task skill |
| [Check release and consumer compatibility](aii-check-release-compatibility/SKILL.md) | Compatibility matrix with observed scope | Task skill |
| [Compare inference results](aii-compare-inference/SKILL.md) | Comparison table with input identity and tolerances | Task skill |
| [Validate a GNN model](aii-validate-gnn/SKILL.md) | Strict parser and type-check diagnostics | Task skill |
| [Validate a GNN model record](aii-validate-gnn-model-record/SKILL.md) | JSON record or structured read error with the exact CLI exit status | Task skill |

## Choose a workflow

- [check-bayes-normalizer-worked-procedure](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/e84e9d83830a208d5ce20198702f80db3361c5c1/tests/export/cascadia/smith_river_homing.geo-infer.json) uses `local`. Catalog status `reference`. Documentary route.
- [gnn-model-record-contract](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/677207b09f88e02ec843f9927ffb5e037b0b1eaf/examples/model_records/incomplete.md) uses `local`. Catalog status `pass`. Recorded run IDs `gnn-model-record-installed-wheel`.
- [gnn-native-transition-axes](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/input/gnn_files/discrete/two_state_bistable.md) uses `local`. Catalog status `pass`. Recorded run IDs `gnn-transition-axis-parity`.
- [gnn-strict-parser](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/ea5132424026d2d3659acff06abbc2eba990fb67/docs/quickstart.md) uses `local`. Catalog status `pass`. Recorded run IDs `gnn-strict-validation`.
- [repo-622673569](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/ea5132424026d2d3659acff06abbc2eba990fb67/docs/quickstart.md) uses `unspecified runtime`. Catalog status `reference`. Documentary route.

The source links identify reviewed procedures. Check the runtime, input and revision listed by the route before using a retained check as evidence. Record a new observation separately.

## Install or refresh

Use the [pinned Active Inference Skills source](https://github.com/ActiveInferenceInstitute/aii-active-inference-skills/tree/472c77a40b751349e09583bae328e5879249ee55) with Python 3.14 or 3.15. Set the source and destination to your checkouts. Review the dry run before installing in a project.

```sh
skills_source=/path/to/aii-active-inference-skills
project=/path/to/agent-project
test "$(git -C "$skills_source" rev-parse HEAD)" = "472c77a40b751349e09583bae328e5879249ee55" && \
PYTHONPATH="$skills_source/src" python3.14 -m aii_skills export \
  --target codex --out "$project" --repository ActiveInferenceInstitute/Generalized_Notation_Notation --dry-run
```

For Claude Code use `--target claude`. For Markdown that can be read without agent discovery use `--target portable`. An existing managed installation can be upgraded after inspecting conflicts. A fresh export to an empty staging directory gives an independent copy for comparison.

The [selection receipt](repository-selection.json) records the host baseline, source revision, closure and route evidence. The [install manifest](.aii-skills-install.json) maps files to SHA-256 hashes. Each skill directory carries its own license and notices.
