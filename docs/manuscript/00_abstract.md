---
author: "{{GNN_FIRST_AUTHOR}}"
institute: "{{GNN_AUTHOR_AFFILIATION}}"
subject: "{{GNN_AUTHOR_AFFILIATION}}"
---

# Abstract {#sec:abstract}

A sensor reports a change in position. Did the object move, or did the sensor drift? A model that attributes both effects to one hidden variable can fit a reading while giving a misleading account of its cause. Sharing the model therefore requires a precise record of what changes over time, what the instrument measures and what the analyst conditions on.

Generalized Notation Notation (GNN) expresses generative models in structured text. We describe a common state-space interpretation and work through two examples from the model library. A binary sensor illustrates how a likelihood and a prior determine the posterior by exact enumeration. A damped oscillator with correlated noise shows how temporal evolution can distinguish position from an unobserved sensor bias. We derive a shared Bayesian update, calculate its finite and Gaussian forms, and separate the assumptions needed for prediction, estimation and action. We then distinguish variational, expected and generalized free energy by the variables each functional takes as arguments.

Three experiments extend the analysis beyond direct readings. We derive the posterior moments when a silent detector might have failed or measured a value below threshold. We then find the correlation at which two different instruments reveal more about the sign of a continuous state than two readings from the more accurate instrument. Finally, two forecasts that agree on the probability of the same reports lead to opposite choices between an ordinary sensor link and a reliable bypass.

The implementation connects these specifications to diagrams, generated programs and run records. We examine {{GNN_EXAMPLE_COUNT}} examples across {{GNN_FAMILY_COUNT}} model families and distinguish the {{GNN_BACKEND_COUNT}} registered renderers from the {{GNN_EXECUTABLE_BACKEND_COUNT}} targets with execution adapters. The examples supply independently checkable mathematical results. Claims about a particular implementation additionally require evidence of the model, algorithm and runtime used.

![From a model file to an inspectable run. The {{GNN_STEP_COUNT}} pipeline steps are grouped by purpose at source revision `{{GNN_GIT_COMMIT}}`.](../../output/figures/gnn_graphical_abstract.png){#fig:graphical_abstract width=100%}
