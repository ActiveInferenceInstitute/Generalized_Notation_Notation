# A thermometer threshold report

## GNNSection

StateSpaceModel

## GNNVersionAndFlags

GNN v1

## ModelName

A thermometer threshold report

## ModelAnnotation

A latent temperature and one noisy thermometer reading in the same cell.
The Gaussian prior and measurement error use variances in squared kelvins.
The instrument reports only whether the reading reached or exceeded the threshold.

## StateSpaceBlock

temperature[1,type=float] # latent temperature
reading[1,type=float] # sensor reading
prior_mean[1,type=float] # prior mean in K
prior_variance[1,type=float] # prior variance in K squared
noise_variance[1,type=float] # sensor variance in K squared
threshold[1,type=float] # alarm threshold in K

## Connections

temperature>reading

## InitialParameterization

prior_mean = 290.0 # prior mean in K
prior_variance = 4.0 # prior variance in K squared
noise_variance = 1.0 # sensor variance in K squared
threshold = 292.0 # alarm threshold in K

## Time

Static

## BoundaryAnnotation

Prose retained from an earlier experiment with α.

## X-NEST-BoundaryAnnotation

A wrapper may attach its own note here.

## X-GNN-BoundaryTrialV1

temperature: unit=K; convention=thermodynamic temperature; support=cell centre; form=distribution
reading: unit=K; convention.reference=absolute zero; support=cell centre; form=interval; convention.bin=at-or-above; instrument=R1

## Footer

A thermometer threshold report
