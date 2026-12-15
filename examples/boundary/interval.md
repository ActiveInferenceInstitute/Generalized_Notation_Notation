# One temperature interval

## GNNSection

StateSpaceModel

## GNNVersionAndFlags

GNN v1

## ModelName

One temperature interval

## ModelAnnotation

A latent temperature and one noisy thermometer reading in the same cell.
The Gaussian prior and measurement error use variances in squared kelvins.
The sensor reports the bin centre. Only the interval membership is observed.

## StateSpaceBlock

temperature[1,type=float] # latent temperature
reading[1,type=float] # sensor reading
prior_mean[1,type=float] # prior mean in K
prior_variance[1,type=float] # prior variance in K squared
noise_variance[1,type=float] # sensor variance in K squared
observed[1,type=float] # reported bin centre in K
half_width[1,type=float] # bin half-width in K

## Connections

temperature>reading

## InitialParameterization

prior_mean = 290.0 # prior mean in K
prior_variance = 4.0 # prior variance in K squared
noise_variance = 1.0 # sensor variance in K squared
observed = 292.0 # reported bin centre in K
half_width = 0.5 # bin half-width in K

## Time

Static

## BoundaryAnnotation

Prose retained from an earlier experiment with α.

## X-NEST-BoundaryAnnotation

A wrapper may attach its own note here.

## X-GNN-BoundaryTrialV1

temperature: unit=K; convention=thermodynamic temperature; support=cell centre; form=distribution
reading: unit=K; convention.reference=absolute zero; support=cell centre; form=interval; convention.bin=centred; instrument=R1

## Footer

One temperature interval
