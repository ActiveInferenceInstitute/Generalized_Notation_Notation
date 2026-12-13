# Forecasting through a switching link

## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

Future sign and link status given two clocked reports

## ModelAnnotation

This static joint distribution encodes one prediction query. A stationary unit Gaussian Ornstein-Uhlenbeck signal and an independent two-state reporting link both have correlation half-life one. An attempt at time zero and another at time one each produce an alarm exactly when the signal is positive and the link is up. Silence includes unannounced loss. The requested forecast time is three.

The hidden categories at the forecast time are positive up, positive down, negative up and negative down. A joint report has order alarm alarm, alarm silence, silence alarm and silence silence. D gives the stationary forecast prior. Each column of A conditions the earlier pair on a later hidden category by Bayes' rule. B holds this category fixed for the single query. The finite model specifies no control decision or second query.

## StateSpaceBlock

A[4,4,type=float]    # Joint report pair given future sign and link
B[4,4,1,type=float]  # Single static query
C[4,type=float]      # Uniform log preference up to a constant
D[4,type=float]      # Future sign and link
s[4,1,type=float]    # Forecast category
o[4,1,type=int]      # Joint record
u[1,type=int]        # No-op

## Connections

D>s
s-A
A-o
s-B
u>B
B>s

## InitialParameterization

A={
  (0.24593449299893783, 0.16395632866595855, 0.17073217366772886, 0.11382144911181921),
  (0.13648977743735632, 0.15098130581098956, 0.15517688922931033, 0.154574249744566),
  (0.18938847444243678, 0.12625898296162455, 0.14394485889089656, 0.09596323926059769),
  (0.4281872551212691, 0.5588033825614275, 0.5301460782120644, 0.6356410618830173)
}

B={
  ( (1.0,), (0.0,), (0.0,), (0.0,) ),
  ( (0.0,), (1.0,), (0.0,), (0.0,) ),
  ( (0.0,), (0.0,), (1.0,), (0.0,) ),
  ( (0.0,), (0.0,), (0.0,), (1.0,) )
}

C={(0.0, 0.0, 0.0, 0.0)}

D={(0.3333333333333333, 0.16666666666666666, 0.3333333333333333, 0.16666666666666666)}

## Equations

P(o) = sum_s A[o,s] D[s]
P(s|o) = A[o,s] D[s] / P(o)

## Time

Static

## X-GNN-ClockedDetector

{"version": 1, "times": [0, 1, 3], "signal_half_life": 1, "link_half_life": 1, "availability": 0.6666666666666666}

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

num_hidden_states: 4
num_obs: 4
num_actions: 1
num_timesteps: 1

## Footer

Compare all four posterior laws with the continuous signal and link calculation at the recorded times.
