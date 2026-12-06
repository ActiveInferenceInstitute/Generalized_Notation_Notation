# input/gnn_files/

The exemplar corpus is grouped by task (`discrete/`, `continuous/`,
`multiagent/`, `hierarchical/`, …). It includes native simulation,
structural specification, and backend-admission examples.

[`INDEX.md`](INDEX.md) is the cold-start index and owns the measured counts: it
lists each spec, its task folder, and applicable backend constraints. Read
it before adding, renaming or moving a spec. Backend admission follows each
model's declared contract.

Declare factored preference and prior vectors with one dimension, for example
`D_f0[4,type=float]`. Readers also accept earlier column declarations such as
`D_f0[4,1,type=float]` with the same vector values. For each three-axis
transition literal, `b_tensor_order` declares the common stored order and a
suffix-specific key such as `b_tensor_order_f0` takes precedence for that
factor. For example, the
[factorized posterior model](structured/factorized_posterior.md) stores
`B_f0[action, previous_state, next_state]`. Factored rendering warns when an
undeclared tensor has more than one stochastic reading.

Factored rendering binds each `A_*`/`C_*` matrix to one observation modality
and each `B_*`/`D_*` matrix to one state factor. A declared connection such
as `A_qc>o_qc` or `s_f0>A_qc` decides first, then a modality or factor named
by the matrix suffix. Connect each likelihood to its parent factors when
several factors or modalities share a size, as the
[factored inspection model](structured/factored_multimodality.md) does.
