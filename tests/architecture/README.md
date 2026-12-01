# Architecture Tests

Pytest contracts for package dependency direction and import surfaces across
`src/gnn/`.

- Static AST edges: `gnn.api` never imports `gnn.cli`; `gnn.operations` imports
  neither transport; `gnn.pipeline` never imports `gnn.report`, `gnn.cli` or
  `gnn.api`.
- Fresh-interpreter `sys.modules` probes: `gnn`, `gnn.parsers`, `gnn.types`,
  `gnn.importers` and `gnn.operations` stay light; API apps and pipeline
  producers do not load the packages they must not depend on; `gnn.render`
  and its framework inventory load no renderer and no NumPy; the `gnn.pipeline`
  root and `gnn.pipeline.receipt_schemas` load only the standard library.

- Core layering (`test_core_layering.py`): the reader core
  (`core_layers.CORE_PACKAGES`) imports only core packages at any scope and,
  in a fresh interpreter, loads no runtime package eagerly or through a lazy
  export; the three upward aliases (`core_layers.UPWARD_ALIASES`) stay pure
  re-exports; the package-graph cycles (`KNOWN_SCCS`) only shrink.

- Reader profile (`test_reader_profile.py`): the modules in
  `gnn.capabilities.READER_PROFILE` run in a fresh interpreter that refuses
  every third-party import except PyYAML and defusedxml (and NumPy for
  continuous extraction), and read the input corpus exactly as the full
  installation does.

See [interop_api.md](../../docs/development/interop_api.md#shared-operations-and-dependency-direction).

Run:

```bash
uv run --frozen pytest tests/architecture -q
```
