# gnn.execute.lean

Lean 4 execution backend for the GNN pipeline: verifies emitted documents
against the `FEP.GnnDocument` typed surface owned by the sibling `fep_formal`
checkout (bridge contract v0.7).

## What this module does

`GNNExecutor` registers `lean` as the ninth execution family. The runner
resolves the canonical fep_formal checkout (`FEP_FORMAL_ROOT` env overrides the
`../fep_formal` default), discovers `*.lean` files and emitted GNN `*.md`
documents under the rendered target directory, and drives
`fep-formal bridge verify-document` for each — writing per-document receipts
into the framework output directory.

## Public API

- `FEP_FORMAL_ROOT_ENV` — environment variable naming the canonical checkout.
- `resolve_fep_formal_root()` — locate + validate the checkout (or `None`).
- `lean_toolchain_available()` — availability probe used by the executor.
- `verify_document(document, receipt=None, *, model, fail_on_warnings,
  gnn_root, timeout)` — verify one document; returns a record with
  `success`, the parsed receipt, or a fail-closed `error`.
- `run_lean_scripts(rendered_simulators_dir, execution_output_dir=None,
  recursive_search=True, verbose=False)` — per-framework runner (same
  signature contract as the other executors); `True` only when every
  document verifies (or there is nothing to verify).


## Receipt output

A successful result requires a zero bridge exit and a freshly written
version-2 receipt whose SHA-256 matches the document bytes before and after
the check. Its status must be `ok`, and both the requested and extracted model
families must match the selected family. With `fail_on_warnings=False`, the
returned receipt can contain advisory warnings.

The bridge writes to a temporary path for each invocation. After checking
the receipt, the runner atomically publishes it to the requested destination.
The destination must be absent or an ordinary version-2 receipt file. Failed
and cancelled calls return failure and keep any previous receipt intact.
Use the current verification result to distinguish a current success from
an artifact retained from an earlier call.

A stem unique in the batch keeps the `<stem>-receipt.json` filename.
Documents with colliding stems use `by-path/<relative-path-sha256>-receipt.json`
under the output directory. The digest covers the document's path relative
to the rendered input root, including its extension. This distinguishes
identical stems across directories and formats. Batch naming depends on
which documents are discovered in that batch. A linked `by-path` directory
is refused before dispatch.

## Scope boundary

`verify-document` proves syntax and `WellFormed` only. It does NOT
auto-prove `DiscreteConforms` / `ContinuousConforms` — that is
research-grade and out of scope (bridge contract v0.7 §13). When the
fep_formal checkout is unavailable the backend is reported skipped, never
silently successful.

Canonical checkout selection uses `FEP_FORMAL_ROOT` before the deprecated
`FEP_LEAN_ROOT` alias, then the `fep_formal` sibling before `fep_lean`.
An invalid explicit override fails closed. `resolve_fep_formal_root` is the
canonical resolver. The deprecated `resolve_fep_lean_root` calls that function.
`FEP_FORMAL_ROOT_ENV` names the canonical variable. `fep_bridge_executable`
selects the console script declared by the checkout's project identity, and
`resolve_fep_formal_root` admits a candidate only when that identity and script
select one physical CLI. Frozen pair pins and proof receipts keep their original
identities; source changes require fresh paired qualification.

Bridge dispatch and toolchain probes derive the exact uv pin from the FEP
checkout metadata and Python from its .python-version. They invoke a
cache-local pinned uv tool and bind only the child to the FEP .venv,
with frozen dependencies, no synchronization or Python downloads. Missing,
malformed or conflicting runtime metadata fails explicitly; caller secrets
are never copied into diagnostic command/environment records. Cancellation
and timeouts remain owned by the subprocess envelope.
