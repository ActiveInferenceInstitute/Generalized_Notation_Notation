# A sensor that reads the previous command

## GNNSection

DelayedRetry

## GNNVersionAndFlags

GNN v1

## ModelName

Which policy filled the queue?

## ModelAnnotation

A single hidden command is pending. At each tick a report describes the
pending command, then a draw from a fixed policy replaces it. The initial
queue holds zero. An unobserved command gives a blank. A visible report
reveals either zero or one. Policy columns are candidate, comparator.
Report rows are blank, zero, one. Command rows are zero, one.

## StateSpaceBlock

D[2,type=float]       # Initial memory
s[2,type=float]       # Pending command
A[3,2,type=float]     # Report given pending command
o[3,type=float]       # Delayed report
B[2,2,type=float]     # Replacement command given policy
u[2,type=float]       # Replacement command

## Connections

D>s
s-A
A-o
B>u
u>s

## InitialParameterization

D={(1, 0)}
A={(0.75, 0.75), (0.25, 0), (0, 0.25)}
B={(0.8, 0.5), (0.2, 0.5)}

## Equations

For fixed policy h, the joint kernel is
P(o[t]=y, s[t+1]=j | s[t]=i, h) = A[y,i] B[j,h].
The first report has law A D. All later reports have law A B[:,h]
under independent replacement and fresh sensing at each tick.

## Time

Discrete

## Footer

A three-symbol observation experiment with a one-tick queue.
