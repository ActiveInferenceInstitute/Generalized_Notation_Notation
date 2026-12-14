---
author: "{{GNN_FIRST_AUTHOR}}"
institute: "{{GNN_AUTHOR_AFFILIATION}}"
subject: "{{GNN_AUTHOR_AFFILIATION}}"
---

# What a state-space specification must preserve {#sec:introduction}

## When two explanations predict the same reading

Suppose a sensor measures the sum of position and bias. Replacing one unit of position with one unit of bias leaves the predicted reading unchanged. Adding a velocity channel can still leave an ambiguity if the same bias enters both instruments. Knowing how position, velocity and bias evolve makes a different experiment possible. Record another sample and ask whether the two explanations continue to predict the same outputs. The answer depends on the transition law and the observation law together [@kalman1963].

This is a modelling question before it is a question about software. A diagram can reveal a missing dependency. A table can distinguish conditional probabilities from linear gains. A program has to implement both the intended temporal order and the treatment of noise. A reader comparing the three needs a way to trace each assumption to a common source. Generalized Notation Notation (GNN) was introduced for this purpose in Active Inference, with linguistic, visual and executable views called the Triple Play [@gnn2023]. We develop the state-space interpretation of that proposal and examine the evidence required for the views to agree.

## From latent processes to decisions

A hidden Markov model for a sequence of symbols and a linear model of a moving object pose the same filtering question. Given the observations available now, what should we believe about the current state? A finite sum answers the first question. Propagating means and covariances suffices in the linear-Gaussian case [@rabiner1989; @kalman1960; @sarkka2023]. Both models can describe processes that the observer cannot influence.

An input changes the question again. Given a prescribed input sequence, we can predict the observations an experiment should produce. To choose the inputs, a decision maker also needs an objective and a statement of which observations will be available at each choice. A partially observable Markov decision process (POMDP) makes those choices explicit through actions, dynamics, observations and a reward criterion [@kaelbling1998]. Active Inference can use preferences over outcomes and the value of information to assess policies [@dacosta2020; @parr2022]. The same transition and observation arrays can consequently support different experiments. Storing the arrays alone does not identify which experiment ran.

## How notation, graphs and programs divide the work

Factor graphs make the local factors of a joint law explicit and support computations such as the forward and backward passes on a chain [@kschischang2001]. Probabilistic programming languages such as Stan provide a way to express a density and perform inference [@carpenter2017]. GNN records named variables, their shapes, dependencies, parameter values and time conventions in a reviewable document. A backend can use this information to construct a factor graph or a program. Determining which factorisation, approximation and numerical conventions survived the translation requires additional checks.

For example, a categorical observation matrix and a continuous observation operator can both have two rows. In the first case a column distributes probability over exclusive outcomes. In the second, both channels can return values at the same instant. The distinction determines which sums must equal one, what the rows mean and what a valid test should compare. A common vocabulary is useful precisely because it lets us state these differences.

The oscillator illustrates what can be read directly from a specification. These declarations come from its `StateSpaceBlock`.

```text
x[3,1,type=float]
y[2,1,type=float]
H[2,3,type=float]
```

The rectangular map has room to combine several coordinates into each reading. It cannot recover a general three-coordinate state from one pair of noiseless outputs. The next step is to inspect `InitialParameterization` for the actual coefficients and `Time` for when the next sample arrives. That information makes the rank calculation in [@sec:system_context] possible.

## Contributions and routes through the evidence

We connect the two sensor examples to a single filtering identity in [@sec:system_context]. The examples lead to different diagnostics, including axis order, covariance propagation and observability. The discussion of action separately identifies the arguments of variational, expected and generalized free energy. The symbol tables in [@sec:symbols_glossary] distinguish repeated names across model families.

For implementers, [@sec:methods] follows the written model through the {{GNN_STEP_COUNT}} pipeline steps, including backend selection and the limits of automated translation. [@sec:artifacts_evidence] and [@sec:reproducibility] distinguish source identity, preserved semantics and numerical agreement. [@sec:limitations_next_steps] proposes tests for richer dynamics. The supplement [@sec:atlas] gives independent calculations for the opening figures so that readers can check the scientific argument without running a simulation framework.
