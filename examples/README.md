# examples/

Worked examples outside the pipeline input corpus.

- [Three free-energy questions for coupled agents](gaussian_paths/README.md) solves for a joint future belief and checks the result against a non-Gaussian alternative.
- [Temperature units and variational free energy](boundary/README.md) compares a point reading, a displayed bin and a single bit that reports whether a threshold was reached.
- Read a compliant model, a noncompliant model, and a missing input through the versioned JSON interface. [Model-record examples](model_records/README.md)
- Compare fresh, merged and copied sensor readings, then decide when the reduction in classification error justifies buying another reading. [Finite classification decisions](finite_decisions/README.md) · [Optional-reading decision table](finite_decisions/README.md#when-should-the-classifier-stop-buying-readings)
- [Which policy filled the queue?](observable_evidence/README.md) compares independent draws, stored commands and copies with or without refresh flags.
- [GraphSpec to RxInfer.jl](rxinfer/README.md) contains the generated Asia-network example checked by `tests/gnn/test_rxinfer_bridge.py`.

The pipeline's exemplar GNN specifications live in the [input corpus](../input/gnn_files/INDEX.md).
