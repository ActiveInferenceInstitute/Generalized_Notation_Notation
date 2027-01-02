# Typed models and API consumer contract

The distribution is `generalized-notation-notation`; [pyproject.toml](../../pyproject.toml)
is authoritative for its version, its Python floor (`>=3.12,<3.15`) and its
only console script (`gnn = gnn.cli:main`). `gnn.__version__` mirrors the pyproject
version, and `gnn.api.MODULE_VERSION` re-exports it. Other version strings in the tree
— for example the LSP fallback's `serverInfo` block — are separate identities and do
not identify the distribution release or either HTTP application below.

## Import setup and canonical declarations

The wheel packages `src/gnn` as the top-level `gnn` package
(`[tool.hatch.build.targets.wheel]` in [pyproject.toml](../../pyproject.toml)), so an
installed consumer imports `gnn.*` directly. A source checkout that runs without
installing needs that checkout's `src` root on `PYTHONPATH`; [run.sh](../../run.sh)
exports exactly that for every gate.

From the checkout root after syncing its environment, this import probe uses the
absolute source root and does not rely on the current directory for imports:

```bash
PYTHONPATH="$PWD/src" uv run --frozen --no-sync python -c 'from gnn.types import ParsedGNN; print(ParsedGNN.__module__)'
```

It prints `gnn.types.definitions`, the module that owns the dataclass.

| Declaration | Owner | Consumer note |
| --- | --- | --- |
| `ParsedGNN` | [`gnn/types/definitions.py`](../../src/gnn/types/definitions.py) | Re-exported by `gnn.types`. |
| `ParseResult` | [`gnn/parsers/common.py`](../../src/gnn/parsers/common.py) | Single authoritative definition, returned by the `gnn.parsers` entry points and re-exported by `gnn.types` and `gnn.types.definitions`; import either surface. |
| `GNNFormat`, `GNNInternalRepresentation` | `gnn.parsers.common` | Single authoritative definitions, re-exported by `gnn.types`; import either surface, not a third copy. |

`ParseResult` has one declaration. `ParseResult()` without a model reports
`success=False`; `ParseResult(model=...)` reports `success=True` unless the caller
passes `success` explicitly. Importing it from `gnn.types` or `gnn.parsers.common`
yields the same class, so neither surface can silently change the contract.

### Symbols downstream repositories import

Public Institute repositories also import a few dozen GNN symbols directly,
most often `gnn.parsers.markdown_parser.MarkdownGNNParser`,
`gnn.type_checker.GNNTypeChecker`, `gnn.parsers.basic.validate_gnn_syntax` and
`gnn.importers.read_pin`.
[`tests/gnn/test_downstream_api_surface.py`](../../tests/gnn/test_downstream_api_surface.py)
lists each one with the repositories that use it and fails when a refactor
removes or moves it. Keep a re-export at the old path, or record the move in
the changelog and tell the listed repositories before removing the case.

## Validation depth

`GNNParsingSystem.parse_file` and `GNNParsingSystem.parse_string` preserve the
format parser's `ParseResult.success`. With `strict_validation=True`, either
entry point attaches `ParseResult.validation_result` after a successful parse.
Inspect its `is_valid`, `errors`, `warnings` and `metadata["available"]` to
distinguish an invalid model from a check that could not run. These diagnostics
cover the parser's internal model semantics. Normative Markdown section
compliance is a separate [importer check](interop.md#importer-conformance).

For a parsed object, `gnn.schema.check_gnn_object` returns `mode` and `errors`.
`draft-2020-12` runs the full JSON Schema. `required-keys` checks that the root
keys are present when the optional `jsonschema` library is unavailable.
Consumers that require field-type validation should check for the full mode
before accepting an empty error list. `validate_gnn_object` still returns an
error list for callers using the existing API.

`gnn parse --json` and `POST /api/v1/parse` distinguish graph structure
from optional probabilistic parameters. A valid interface declaration can
return variables and connections without `pomdp`. That key requires at
least one parsed parameter with `InitialParameterization` provenance.
A `pomdp` object can still be incomplete. Use `gnn extract --strict` and
check the intended backend before treating a model as executable.

## Model records and model kinds

A consumer that reads models out of process can ask for one versioned record
instead of composing the parser, extractor, classifier and gates itself:

```bash
PYTHONPATH="$PWD/src" uv run --frozen --no-sync python -m gnn.model_record input/gnn_files/discrete/actinf_pomdp_agent.md
```

[`gnn.model_record.read_model`](../../src/gnn/model_record.py) returns a
`gnn-model-record/v1` mapping: the installed GNN identity, the source digest,
the Markdown parser's view (variables with their verbatim declaration text,
connections, parameters, ontology annotations, and every other section
verbatim under `model.sections`), the `gnn.extract` payload with its collected
errors, the model-kind set, the compliance gate (`validate_gnn_syntax`), the
type checker, and ontology label resolution. `compliant` is true only when both
gates pass. The record is deterministic for a given file and revision. The CLI
prints the record and exits 0 for a compliant model, 1 otherwise.

When a numeric literal overflows, the record preserves the source identity and
diagnostics and sets `extraction` to `null`. A reader can parse the JSON and
inspect `extraction_errors` without accepting a non-finite probability or
substituting another value. For a [controlled observation](../../src/gnn/extract/README.md),
check the declared order and observation axis before using the likelihood.

Use `gnn.model_record.model_record_schema()` to load the draft 2020-12
[JSON Schema](../../src/gnn/schemas/model_record.schema.json) from a source
checkout or installed wheel. Additional fields are allowed within v1.
Run a consumer in a separate interpreter by reading the CLI's stdout, then
validate the record, check `compliant`, and inspect the extraction diagnostics
and matrix provenance needed for the intended computation. The CLI returns
a separate `{"status":"error","error":{"type":...,"message":...}}` object for
unreadable or non-UTF-8 input. The [worked examples](../../examples/model_records/README.md)
show both kinds of exit 1 and a success. A source checkout can shadow an
installed wheel.

### Read with a pinned release

Resolve the reviewed public tag to its full Git commit and compare that commit
with the release evidence. Install from the public repository at that commit in
a clean interpreter. The command below takes the reviewed values in
`GNN_RELEASE_COMMIT` and `GNN_PACKAGE_VERSION`.

```bash
uv pip install "generalized-notation-notation @ git+https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git@${GNN_RELEASE_COMMIT}"
python -m gnn.model_record MODEL.md --compact \
  --expected-version "$GNN_PACKAGE_VERSION" --expected-commit "$GNN_RELEASE_COMMIT"
```

The reader reports the Git commit when the installed distribution owns the
reader file, its package and runtime versions agree, and its installed origin
metadata names the upstream Git repository and an exact commit. The two
expected-identity options must be supplied together. If identity differs or
is missing, the command exits 1 with `ReaderIdentityMismatch` in the CLI
error object. In Python, `gnn.model_record.gnn_identity()` returns the same
`{"version": str, "commit": str | None}` identity without reading a model.
Wheel and source-checkout runs can emit a record with a null commit when
identity options are omitted. Source admission using the trusted
bootstrap and manifest remains available through the
[importer conformance guide](interop.md#frozen-pre-import-resources).

For typed consumers, `gnn.extract.pomdp_extractor` exports
`extract_pomdp_from_file`, `extract_pomdp_from_content`, `POMDPStateSpace`,
`canonicalize_pomdp`, and `declared_b_order`. The last function resolves a
model parameter's declared transition order and returns an empty string when
the declaration is absent. Axis-sensitive consumers must inspect extraction
provenance before interpreting stored tensors.

Model-kind classification lives in the stdlib-only leaf
[`gnn.extract.model_kinds`](../../src/gnn/extract/model_kinds.py):
`ModelKind`, `detect_model_kinds`, `detect_model_kind`, and
`model_kinds_from_extraction` for a `gnn.extract` payload (which now carries
`gnn_section`). `gnn.render.pomdp_contract` re-exports the same objects, so
existing imports are unchanged; importing the leaf or the record reader does
not load NumPy.

## Capability manifest

A consumer that decides backend admission, or checks which formats and
contract versions an installation supports, reads one document instead of
importing the render stack:

```bash
PYTHONPATH="$PWD/src" uv run --frozen --no-sync python -m gnn.capabilities --kinds factored,continuous
```

[`gnn.capabilities`](../../src/gnn/capabilities.py) returns the
`gnn-capabilities/v1` mapping (`capabilities()`): parse and serialize formats
with their extensions, the model kinds and their precedence, each render
framework's declared capabilities, option schema, refused and admitted model
kinds, the framework sets (`render`, `default`, `lite`, `execution_only`), the
extension-section registry, and the versions of `gnn-model-record/v1`,
extraction `1.x`, the importer pin, the run receipts and their schema `$id`s.
`admissible_frameworks(kinds)` returns the frameworks whose declarations admit
a model-kind set (for example the `model_kinds` of a model record), and
`kind_admission(framework, kinds)` returns the refusal reason with the render
gate's prefix. Admission is kind-level: a framework it rules out refuses every
model of that kind set, and an admitted framework can still refuse one model
for missing matrices, a planning horizon or an execution contract. `gnn
capabilities --json` prints the same document in the CLI envelope. Importing
the module loads no renderer, no parser and no NumPy.

Use the kind query to narrow a selection, then check the
[model's render result](../../src/gnn/render/README.md#current-render-receipts).
For example, two flat models can differ only in their likelihood matrix.
THRML admits the kind but [refuses structural zeros](../../src/gnn/render/README.md#model-kinds).
A strict Step 11 invocation can exit 0 with only unsupported pairs. Require
a successful result and a verified artifact for the source and framework
you need.

The [installed command](../../src/gnn/cli/README.md#installed-commands)
inventory comes from distribution metadata in the current environment.
[Section diagnostics](../../src/gnn/schema/SPEC.md#components) run through
callbacks registered in the current process. A
[registered extension section](../../src/gnn/schemas/extension_registry.py)
requires a reviewed registry change. None of these mechanisms registers a
Step 11 renderer.

## Reader install profile

A consumer that only reads models needs PyYAML and defusedxml, not the
pipeline's scientific stack. The reader modules are listed in
`gnn.capabilities.READER_PROFILE` (and under `profiles.reader` in the
capability document): `gnn.parsers`, `gnn.extract` (with
`pomdp_extractor` and `model_kinds`), `gnn.type_checker`,
`gnn.schemas.section_contract`, `gnn.schemas.extension_registry`,
`gnn.importers`, `gnn.model_record`, `gnn.ontology.bridge`,
`gnn.capabilities` and `gnn.pipeline.receipt_schemas`.

| Distribution | Needed for |
| --- | --- |
| `pyyaml` | every reader (the parser registry imports the YAML format) |
| `defusedxml` | every reader (the XML-family parsers) |
| `numpy` | extracting linear-Gaussian (continuous) models only; without it their extraction reports an error and parsing, compliance, the type checker and discrete extraction are unchanged |

The core dependencies in `pyproject.toml` install the whole pipeline, so a
reader installs the wheel without its dependencies and adds the profile.
Download and verify the wheel as in the [wheel setup](../SETUP.md#start-with-the-released-wheel),
then:

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python --no-deps "$wheel"
uv pip install --python .venv/bin/python pyyaml defusedxml  # add numpy for continuous models
```

The profile and its test describe this source revision; a released wheel
carries the reader modules of its own release.

Matplotlib (type-check plots) and psutil (host metrics) are optional to the
readers: their imports are guarded. `tests/architecture/test_reader_profile.py`
runs the reader modules in a fresh interpreter that refuses every other
third-party import, reads the whole input corpus as model records and builds
the capability document, and requires the records to equal the full
installation's.

**Packaging proposal (a decision for a later release).** An optional extra cannot remove
core dependencies, so a `reader` extra alone would not shorten the install.
Two options keep existing `pip install generalized-notation-notation` users
on the full pipeline:

1. Publish a second distribution (for example `generalized-notation-notation-core`)
   from the same source, containing the reader modules with `pyyaml` and
   `defusedxml` as dependencies and a `continuous` extra for `numpy`; the
   full distribution depends on it at the same version and keeps every
   current dependency.
2. In a major release, move the scientific stack into a `pipeline` extra and
   make the plain install the reader profile, with a migration note for
   `pip install "generalized-notation-notation[pipeline]"`.

Either option keeps the reader test above as its contract and needs a wheel
check that installs only the reader requirements in a fresh environment. The
[backlog](../../TO-DO.md) tracks the decision.

## Run receipts

A consumer can read three run-level JSON Schemas without importing the
execution engine. They cover `run_summary_identity` (the
identity fields of `00_pipeline_summary/pipeline_execution_summary.json`),
`run_manifest_index` (`v3_run_manifest/index.json`, schema 3.2) and
`run_replay` (the `gnn.run_replay/v1` receipt from `gnn replay --json`).
[`gnn.pipeline.receipt_schemas`](../../src/gnn/pipeline/receipt_schemas.py)
loads them from package data and computes `summary_sha256`; it and the lazy
`gnn.pipeline` root import only the standard library. See
[durable runs](durable-runs.md).

For Step 11, look up `render_processing_summary` in
`capabilities()["contracts"]["receipt_schemas"]`. This map is additive.
Consumers that pinned an exact set of three keys should check the keys they
use instead. The three existing IDs and the `gnn-capabilities/v1` envelope are
unchanged. For an older installation without this key, or a summary without a
version, retain historical inspection and rerender before requesting strict
verification. [Verify one render](../../src/gnn/render/README.md#verify-one-render)
shows how to bind a source, framework, run, configuration and output files.

## HTTP applications

`gnn serve --surface` selects the factory. Both factories are in the `api` extra
(`uv sync --extra api`) and both default to `127.0.0.1:8000`
(`gnn.api.DEFAULT_API_HOST` / `DEFAULT_API_PORT`).

| Surface | Factory | What it serves |
| --- | --- | --- |
| `runs` (default) | `gnn.api.app:create_app` via `start_server` | Pipeline-as-a-service runs over the shared pipeline entry points. |
| `jobs` | `gnn.api.server:create_app` via `run_server` | Job submission, status and cancellation. |
| `both` | `runs` on the selected port, `jobs` on port+1 | Both ports must be available. A listener startup failure stops the pair and returns a CLI error. |
| `website` | `gnn.website.serve` | Static server over the generated output tree (port 8090). |

Both FastAPI factories call `install_exception_handlers` from
[`gnn/api/responses.py`](../../src/gnn/api/responses.py) and `register_parity_routes`
from [`gnn/api/parity.py`](../../src/gnn/api/parity.py), so they share one
envelope and one CLI-parity route set. Their remaining routes differ; the
[API guide](../../src/gnn/api/README.md) is the route owner.

The canonical envelope for every non-streaming endpoint is
`{status, data, error, meta}`: `status` is `success` or `error`, `error` carries
`{code, message, details}`, and `meta` always includes a timezone-aware `timestamp`.
Request-validation failures return HTTP 422 with code `validation_error`, HTTP
exceptions map to stable codes, and unhandled exceptions return HTTP 500 with
`internal_error`. Binding to a non-loopback host requires `GNN_API_KEY`, or an explicit
`GNN_ALLOW_INSECURE_BIND=1`.

## Shared operations and dependency direction

The CLI, the HTTP parity routes and the template MCP tools are transports over
one implementation in `gnn.operations`, which imports neither transport:

| Operation module | Owns | Transports |
| --- | --- | --- |
| [`gnn.operations.commands`](../../src/gnn/operations/commands.py) | validate check chain, parse payload, extract defect verdicts, preflight severities, atomic `PIPELINE_REPORT.md` publication | `gnn validate/parse/extract/preflight/report`; `POST /api/v1/{validate,parse,extract,preflight,report}` |
| [`gnn.operations.templates`](../../src/gnn/operations/templates.py) | template index, checksums, symlink-refusing atomic pull | `gnn templates`, `gnn pull`; `GET /api/v1/templates[/{name}]`, `POST /api/v1/pull`; template MCP tools |

Each adapter maps the shared outcome onto its own contract only: CLI exit codes
`0`/`2`/`1`; HTTP `200` with `data.exit_code` `0` or `2`, `400` for a would-be
exit 2 under `strict=True` or a `PathValidationError`, `404` for a missing path,
`409` for a template destination collision or symlink. `gnn.cli.commands` and
`gnn.cli.templates` remain re-export facades, and template records keep their
`package://gnn.cli/...` sources because the template data still ships in
`src/gnn/cli`. Import `gnn.operations` in new code; the package root is lazy and
loads no submodule until a name is used.

Dependency direction is pinned by
[`tests/architecture/test_dependency_direction.py`](../../tests/architecture/test_dependency_direction.py):

- `gnn.api` never imports `gnn.cli`; `gnn.operations` imports neither.
- `gnn.pipeline` never imports `gnn.report`, `gnn.cli` or `gnn.api`. Ledger and
  `PIPELINE_REPORT.md` renderers live with their pipeline producers
  (`gnn.pipeline.cross_framework_reliability`, `gnn.pipeline.semantic_fidelity`,
  `gnn.pipeline.summary_wiring`); the same-named `gnn.report` modules re-export
  them with byte-identical Markdown.
- In a fresh interpreter, importing `gnn`, `gnn.parsers`, `gnn.types`,
  `gnn.importers` or `gnn.operations` leaves `gnn.report`, `gnn.execute`,
  `gnn.cli`, `gnn.api`, `jax`, `matplotlib` and `pandas` unloaded, and building
  either FastAPI app leaves `gnn.cli` unloaded.
- `gnn.extract` never imports `gnn.render`; `gnn.render.pomdp_contract`
  re-exports the model-kind detector from `gnn.extract.model_kinds`, and
  importing that leaf or `gnn.model_record` also leaves NumPy unloaded.
- Importing `gnn.capabilities` and building its document loads no renderer, no
  parser and no NumPy.
- `gnn.render` re-exports lazily: importing the package,
  `gnn.render.framework_registry` or `gnn.render.admission` loads no renderer
  and no NumPy, and every `from gnn.render import X` still resolves.
- `gnn.pipeline` re-exports lazily: the package root and
  `gnn.pipeline.receipt_schemas` load only the standard library, and
  `gnn.pipeline.run_manifest` loads pydantic but not NumPy.

The static checks resolve relative, function-scope, `TYPE_CHECKING` and literal
`importlib.import_module` imports, so moving an edge into a function or a
string does not hide it.

The reader core is decycled from the runtime layers
([`tests/architecture/test_core_layering.py`](../../tests/architecture/test_core_layering.py)).
The core packages (`gnn.utils`, `gnn.parsers`, `gnn.schemas`, `gnn.schema`,
`gnn.extract`, `gnn.types`, `gnn.type_checker`, `gnn.schema_validator`,
`gnn.model_record`, `gnn.importers`, `gnn.frameworks`, `gnn.ontology` and the
RxInfer interchange modules) import only core packages, in any scope, and in a
fresh interpreter importing every core module and resolving every lazily
exported core name loads no runtime package. The primitives they share with the
runtime live in standard-library leaves that the runtime re-exports (the run
context, the subprocess envelope and sandbox, the julia probe, worker-limit
admission, the model-source filename rule); the type checker and the schema
validator take model-source selection and the round-trip tester by injection.
Three upward alias modules in `gnn.utils.pipeline_orchestration` re-export the
registry-bound helpers that moved to `gnn.pipeline` and form a frozen allowlist
([`core_layers.py`](../../tests/architecture/core_layers.py)) that may only
shrink. The strongly connected components of the package graph are frozen too,
so an import cycle can only shrink.

## Version limits

- Python `>=3.12,<3.15`, declared once in [pyproject.toml](../../pyproject.toml).
- uv `>=0.13.6,<0.14` ([uv.toml](../../uv.toml) `required-version`); CI and the
  Dockerfile install the exact `0.13.6`.
- The HTTP surfaces are an optional group; install the `api` extra before importing
  them. Importing a class does not establish native backend readiness.

See the [interoperability guide](interop.md) for the cross-axis map and
[benchmark contracts](interop_research.md) for producer entry points and result shapes.
