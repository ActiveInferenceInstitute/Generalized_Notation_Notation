# Decisions from a three-outcome sensor

## GNNSection

FiniteObservationExperiment

## GNNVersionAndFlags

GNN v1

## ModelName

Fine and merged sensor reports

## ModelAnnotation

A sensor observes one of two hidden classes. Its three possible outcomes are
labelled 0, 1 and 2. A reporting device merges outcomes 0 and 1. The decision
is to guess the class after receiving the sensor outcome or its merged report.
A wrong guess costs one unit, a correct guess costs zero.

## StateSpaceBlock

D[2,type=float]       # Class prior
A[3,2,type=float]     # P(sensor outcome | class)
K[2,3,type=float]     # P(report | sensor outcome)
s[2,type=float]       # Hidden class, one-hot
o[3,type=float]       # Sensor outcome, one-hot
r[2,type=float]       # Merged report, one-hot

## Connections

D>s
s-A
A-o
o-K
K-r

## InitialParameterization

D={(0.5, 0.5)}
A={(0.75, 0.125), (0.25, 0.375), (0.0, 0.5)}
K={(1, 1, 0), (0, 0, 1)}

## Equations

The fine joint mass is J[o,s] = A[o,s] D[s]. The merged joint mass is
M[r,s] = sum_o K[r,o] J[o,s]. Under zero-one loss the optimal decision
at each report selects a class with largest joint mass in that row.

## Time

Static

## Footer

Fine and merged sensor reports, a one-observation decision experiment.
