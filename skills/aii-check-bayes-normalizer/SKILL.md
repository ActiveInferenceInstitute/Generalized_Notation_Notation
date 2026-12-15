---
name: aii-check-bayes-normalizer
description: "Calculate the prior predictive probability of a categorical observation and test whether matching posteriors conceal a change in evidence."
---


# Check a Bayes normalizer

Calculate the prior predictive probability of a categorical observation and test whether matching posteriors conceal a change in evidence.

## Procedure

1. Align prior and likelihood by state label. Multiply each prior entry by the cue likelihood under that state.
2. Sum the joint masses to obtain the cue probability. Divide each joint mass by this probability to obtain the posterior.
3. When comparing two calculations, compare cue probabilities before posterior coordinates. Record the cue, prior and model for each result.

## Stop condition

Stop the posterior calculation if the cue probability is zero. Report the impossible observation under the declared model.

## Worked case

Use the [worked case](references/worked-case.md) to check a known input and see how the result changes under the negative control.

## Inputs

- Named states with a normalized prior
- A named cue and its conditional likelihood in each state

## Expected outputs

- Prior predictive cue probability and a posterior over the same ordered states
- An impossible-cue or prior-mismatch diagnostic

## Sources

- <https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/e84e9d83830a208d5ce20198702f80db3361c5c1/tests/export/cascadia/smith_river_homing.geo-infer.json>
