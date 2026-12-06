# GNN Example: Factored Inspection Agent with Three Observation Modalities

# GNN Version: 1.0

# A factored POMDP whose likelihoods depend on different subsets of
# equal-sized state factors and whose modalities are named for what they
# observe. The declared connections bind each A_*/C_* matrix to its modality
# and each likelihood to its state-factor parents.

## GNNSection

ActInfFactored

## GNNVersionAndFlags

GNN v1

## ModelName

Factored Inspection Agent

## ModelAnnotation

An inspection agent tracks two binary hidden state factors: the quality of
the current batch `s_f0` (conforming, defective) and the condition of the
production line `s_f1` (calibrated, drifting). It receives three binary
observation modalities:

- `o_qc`: the quality-control assay (pass, fail), which depends on the batch only
- `o_gauge`: a dimensional gauge (in tolerance, out of tolerance), which
  depends on both the batch and the line
- `o_trip`: the line trip sensor (quiet, tripped), which depends on the line only

The action `u` either continues production or recalibrates the line. Every
state factor and modality has two values, so matrix shapes alone cannot tell
which factor `A_qc` or `A_trip` reads. The `## Connections` section declares
those parents. All probabilities are strictly positive.

## StateSpaceBlock

# Hidden state factors

s_f0[2,1,type=float]      # Factor 0: batch quality (conforming, defective)
s_f1[2,1,type=float]      # Factor 1: line condition (calibrated, drifting)

# Observation modalities

o_qc[2,1,type=int]        # Quality-control assay (pass, fail)
o_gauge[2,1,type=int]     # Dimensional gauge (in tolerance, out of tolerance)
o_trip[2,1,type=int]      # Line trip sensor (quiet, tripped)

# Actions

u[2,1,type=int]           # 0: continue production, 1: recalibrate the line

# Likelihood matrices (one per modality)

A_qc[2,2,type=float]      # P(o_qc | s_f0)
A_gauge[2,2,2,type=float] # P(o_gauge | s_f0, s_f1)
A_trip[2,2,type=float]    # P(o_trip | s_f1)

# Transition matrices (one per factor)

B_f0[2,2,type=float]      # Batch quality transitions (not controlled)
B_f1[2,2,2,type=float]    # Line condition transitions under each action

# Preferences and priors

C_qc[2,type=float]        # Preference over assay outcomes
C_gauge[2,type=float]     # Preference over gauge readings
C_trip[2,type=float]      # Preference over trip sensor readings
D_f0[2,type=float]        # Prior over batch quality
D_f1[2,type=float]        # Prior over line condition

## Connections

D_f0>s_f0
D_f1>s_f1
s_f0>B_f0
B_f0>s_f0
(s_f1, u)>B_f1
B_f1>s_f1
s_f0>A_qc
A_qc>o_qc
(s_f0, s_f1)>A_gauge
A_gauge>o_gauge
s_f1>A_trip
A_trip>o_trip
C_qc>o_qc
C_gauge>o_gauge
C_trip>o_trip

## InitialParameterization

# A_qc[o_qc][s_f0]: a defective batch usually fails the assay

A_qc={
  (0.9, 0.2),
  (0.1, 0.8)
}

# A_gauge[o_gauge][s_f0][s_f1]: a defect or line drift pushes readings out of tolerance

A_gauge={
  ( (0.95, 0.6), (0.3, 0.1) ),
  ( (0.05, 0.4), (0.7, 0.9) )
}

# A_trip[o_trip][s_f1]: the trip sensor mostly reports line drift

A_trip={
  (0.85, 0.25),
  (0.15, 0.75)
}

# B_f0[next][previous]: batches mostly keep their quality between steps

B_f0={
  ( (0.9, 0.2), (0.1, 0.8) )
}

# B_f1[action][previous][next]: continuing lets the line drift; recalibrating restores it

B_f1={
  ( (0.85, 0.15), (0.1, 0.9) ),
  ( (0.95, 0.05), (0.8, 0.2) )
}

# Preferences favour passing assays, in-tolerance readings and a quiet line

C_qc={(1.0, -1.0)}
C_gauge={(0.5, -0.5)}
C_trip={(0.5, -1.0)}

# Priors

D_f0={(0.8, 0.2)}
D_f1={(0.7, 0.3)}

## Equations

# Each modality depends only on its declared parents:
# P(o_qc, o_gauge, o_trip | s_f0, s_f1)
#   = A_qc[o_qc, s_f0] * A_gauge[o_gauge, s_f0, s_f1] * A_trip[o_trip, s_f1]
# P(s_f0', s_f1' | s_f0, s_f1, u) = B_f0[s_f0', s_f0] * B_f1[s_f1', s_f1, u]
# Preferences add over modalities: C(o) = C_qc[o_qc] + C_gauge[o_gauge] + C_trip[o_trip]

## Time

Dynamic
DiscreteTime=t
ModelTimeHorizon=10

## ActInfOntologyAnnotation

s_f0=HiddenStateFactor0
s_f1=HiddenStateFactor1
o_qc=ObservationModality0
o_gauge=ObservationModality1
o_trip=ObservationModality2
u=Action
A_qc=LikelihoodMatrixModality0
A_gauge=LikelihoodMatrixModality1
A_trip=LikelihoodMatrixModality2
B_f0=TransitionMatrixFactor0
B_f1=TransitionMatrixFactor1
C_qc=PreferenceModality0
C_gauge=PreferenceModality1
C_trip=PreferenceModality2
D_f0=PriorFactor0
D_f1=PriorFactor1

## ModelParameters

num_hidden_states: 4
num_obs: 8
num_hidden_states_factor0: 2
num_hidden_states_factor1: 2
num_obs_modality0: 2
num_obs_modality1: 2
num_obs_modality2: 2
num_actions: 2
b_tensor_order_f1: action_previous_state_next_state
num_factors: 2
num_modalities: 3
num_timesteps: 10

## Footer

Factored Inspection Agent v1.0. Two state factors and three observation
modalities bound to their parents through the declared connections.

## Signature

Cryptographic signature goes here
