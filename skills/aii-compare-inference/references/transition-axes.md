# PyMDP and RxInfer on a shared observation and action tape

Use the v6.0.0 GNN two-state bistable fixture to guard a transition-axis change. First run `gnn validate input/gnn_files/discrete/two_state_bistable.md --strict` in the pinned environment. Use `extract_pomdp_from_file(..., strict_validation=True, strict_probabilities=True, on_error="raise")` to recover the authored matrices. Check the explicit `action_next_state_previous_state` declaration and preserve the original values. `canonicalize_pomdp()` returns a separate tensor ordered `next_state_previous_state_action`. Verify that the new tensor is the declared permutation and that each column sums to one over the next-state axis.

Use observations `[0, 1, 0]` and actions `[0, 1]` with the checked-in prior. After each action, propagate the previous posterior with that action's transition matrix before scoring the next observation. The exact left-state posteriors are `4/5`, `7/19`, and `468/541`. Compare PyMDP's native filtering with the terminal state marginal of each observation prefix in GNN's committed Julia `GnnRxInferModels.pomdp_model` environment. Convert state, observation, and action indices at the Python-to-Julia boundary. Declare the absolute tolerance `1e-6` before comparing. Report full-sequence smoothing as a separate quantity.

Swap the two action slices while keeping the original labels and evidence tape. Verify the swapped tensor still has the original shape and stochastic columns, then require the analytic comparison to detect the changed result. Two backends can still agree after they receive the same incorrectly oriented tensor. [Replay commands and original receipts](https://github.com/ActiveInferenceInstitute/aii-active-inference-skills/blob/221ebcf765e8468104433865cbc4a1ff39864694/evidence/model-v02/README.md) [Pinned bistable fixture](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/input/gnn_files/discrete/two_state_bistable.md) · [Native RxInfer model tests](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/src/gnn/execute/rxinfer/test_models.jl)

## Locate the first difference

| Observation | Next check |
| --- | --- |
| Differences first appear before the first selected action | Inspect the state prior and the likelihood column or row for the first observation. |
| The first posterior agrees, then the next state marginal diverges | Inspect the applied action, transition permutation and the time at which the update occurs. |
| Both engines agree with each other and disagree with the analytic baseline | Inspect shared extraction, canonicalization and the fixture. Keep both backend comparisons with the analytic values. |
| The swapped-action run also agrees with the analytic baseline | Check whether the control produced a distinct tensor and that an affected action was actually used. The control has yet to establish sensitivity. |

Record each diagnosis as a hypothesis until a fixed-input comparison confirms it.

## Check that matching vectors use matching labels

A backend that reports labels `[warm, cold]` and masses `[0.65, 0.35]` agrees with another reporting `[cold, warm]` and `[0.35, 0.65]`. Align by verified label identity before computing a residual. Then hold the labels fixed and swap the masses in one output. The comparison should detect a residual of 0.30 even though both arrays still normalize.

## Compare the cue probability before accepting a posterior match

In the [Homeward export](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/e84e9d83830a208d5ce20198702f80db3361c5c1/tests/export/cascadia/smith_river_homing.geo-infer.json), condition on observation index 1 before motion. Preserve the H3 order. For the weak sensor sum the first three rows of A and assign one quarter of that habitat mass to the faint cue. Multiply each likelihood by the corresponding prior, sum those weights to obtain the cue probability, then normalize.

| State indices and prior | Reference cue | Weak cue | Reference posterior | Weak posterior |
| --- | ---: | ---: | --- | --- |
| (0, 1) with (3/4, 1/4) | 57/128 | 19/128 | (18/19, 1/19) | (18/19, 1/19) |
| (0, 17) with (1/25, 24/25) | 3/80 | 3/80 | (3/5, 2/5) | (1/5, 4/5) |

In the first row the supported weights differ by a common factor of three. The second row is a constructed control with different support. Equal evidence there accompanies opposite location rankings. Report cue probability, state labels and posterior separately. This tests a single update before movement.
