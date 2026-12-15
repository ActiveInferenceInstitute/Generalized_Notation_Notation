# RxInfer and a closed-form reference

Use ActInf_RxInfer's bundled coin-flip example in a separate Julia project environment. Record the Julia version and actual resolved package versions because the example has compatibility bounds without a committed `Manifest.toml`.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.status()'
julia --project=. examples/coin_flip.jl
```

Read the GNN prior, seeded observation count, and observed successes. The Beta posterior parameters are `α + successes` and `β + failures`. Independently compute the posterior mean from those parameters. Compare the RxInfer result with that reference, using the tolerance of the pinned test suite or declaring your own before execution. The documented run at that revision uses 371 successes in 500 trials and reports mean `0.7400793650793651`. [ActInf_RxInfer example and runtime scope](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer/blob/a51bae85139ba1e2a60b56de5b4e2f48da03c422/README.md)

## Compare the shape of the posterior

Record the analytic and observed posterior parameters in the same order. With Beta(2,2) and Beta(4,4), both means are 1/2. Their variances are 1/20 and 1/36 respectively. A comparison claiming agreement on the distribution needs both shape parameters or equivalent independently checked statistics. If the tool exposes only the mean, report agreement on that narrower quantity and identify the missing diagnostic.
