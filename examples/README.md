# examples/

Worked examples outside the pipeline input corpus.

- [Three free-energy questions for coupled agents](gaussian_paths/README.md) solves for a joint future belief and checks the result against a non-Gaussian alternative.
- [Temperature units and variational free energy](boundary/README.md) compares conditioning on a point with observing a bin and recovering the coarser posterior from two finer reports.
- Read a compliant model, a noncompliant model, and a missing input through the versioned JSON interface. [Model-record examples](model_records/README.md)
- Compare fresh, merged and copied sensor readings, then decide when the reduction in classification error justifies buying another reading. [Finite classification decisions](finite_decisions/README.md) · [Optional-reading decision table](finite_decisions/README.md#when-should-the-classifier-stop-buying-readings)
- [GraphSpec to RxInfer.jl](rxinfer/README.md) contains the generated Asia-network example checked by `tests/gnn/test_rxinfer_bridge.py`.

The pipeline's exemplar GNN specifications live in the [input corpus](../input/gnn_files/INDEX.md).
