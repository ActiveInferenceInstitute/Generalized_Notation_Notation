# Sign of a standard normal state with fixed instrument sequence AA

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Joint binary reports with plan AA

## ModelAnnotation

A single draw from this model represents a pair of reports. Fix both instruments before measuring. The measured state is standard normal and independent of jointly Gaussian zero-mean sensor errors. Instrument A has noise standard deviation 1/sqrt(3) and instrument B has 1. Repeated readings from the same instrument have noise correlation 0.75. Different instruments have independent errors. Each working detector reports the sign of the state plus its error. Delivery is reliable.

The latent categories are positive and negative in that order. The outcomes are ++, +-, -+, -- in that order. The static action is a no-op. Compare the four fixed plans externally. The reduced state does not encode a magnitude or an evolving signal.

## StateSpaceBlock

A[4,2,type=float]    # Joint report likelihood given sign
B[2,2,1,type=float]  # Identity for the single no-op action
C[4,type=float]      # Uniform log preferences up to an additive constant
D[2,type=float]      # Equiprobable signs
s[2,1,type=float]    # Latent sign
o[4,1,type=int]      # One joint outcome
u[1,type=int]        # Fixed no-op

## Connections

D>s
s-A
A-o
s-B
u>B
B>s

## InitialParameterization

A={
  (0.7767662922046727, 0.11009962553800609),
  (0.05656704112866059, 0.05656704112866059),
  (0.05656704112866059, 0.05656704112866059),
  (0.11009962553800609, 0.7767662922046727)
}

B={
  ( (1.0,), (0.0,) ),
  ( (0.0,), (1.0,) )
}

C={(0.0, 0.0, 0.0, 0.0)}

D={(0.5, 0.5)}

## Equations

P(o) = sum_s A[o,s] D[s]
P(s|o) = A[o,s] D[s] / P(o)

## Time

Static

## ActInfOntologyAnnotation

A=LikelihoodMapping
B=TransitionMatrix
C=Preference
D=Prior
s=HiddenState
o=Observation
u=Action

## ModelParameters
b_tensor_order: next_state_previous_state_action

num_hidden_states: 2
num_obs: 4
num_actions: 1
num_timesteps: 1

## Footer

This likelihood preserves information about state sign in the pair of reports for fixed plan AA.
