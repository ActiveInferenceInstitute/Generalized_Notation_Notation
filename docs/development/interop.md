# GNN interoperability guide

Explore the [finite channels lab](channel_lab.html) and [companion papers](manuscript_atlas.md#compare-the-companion-papers) for worked examples of inference, transport and replay.

`generalized-notation-notation` is the installed distribution. Its version, Python
floor and console script are declared in [pyproject.toml](../../pyproject.toml)
(Python `>=3.12,<3.15`, and `gnn = gnn.cli:main`). The current release is
[v6.0.0](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v6.0.0)
(`fe5f9cc0d717e71e3855e0029843da4cc98ef3d4`); consumers moving from 5.x read
[Migrating to 6.0](../releases/migrating_to_6_0.md). To install a released
wheel and verify its download digest without cloning the repository, follow the
[wheel setup](../SETUP.md#start-with-the-released-wheel). Use installed package
metadata to read the release version. The current source also exposes it through
`gnn --version`.

| Axis | Canonical surface | Consumer guidance |
| --- | --- | --- |
| Typed data and models | [Typed/API contracts](interop_api.md); [`gnn.types`](../../src/gnn/types/); [parser common types](../../src/gnn/parsers/common.py) | Import the declaration for the specific layer you consume. The installed distribution exposes the `gnn` package; a source checkout needs that checkout's `src` root on `PYTHONPATH`. `ParseResult` has one declaration (`gnn.parsers.common`); `gnn.types` re-exports that same class, so every public import path shares its success semantics and attributes. |
| Benchmarks | [Research contracts](interop_research.md); [scaling harness](../../scripts/experiments/run_pymdp_gnn_scaling_analysis.py); [performance tests](../../tests/pipeline/test_pipeline_performance.py) | Use each producer's exact entry point and result shape. There is no shared benchmark-worker adapter or common result envelope across projects. |
| Documentation | [Root index](../../INDEX.md); [documentation index](../INDEX.md); [guided tour](../START_HERE.md) | Maintained documentation lives under `docs/`. The guides link to the same contract owners and the [canonical backlog](../../TO-DO.md). |
| API surface | [Typed/API contracts](interop_api.md); [CLI](../../src/gnn/cli/README.md); [HTTP applications](../../src/gnn/api/README.md); [MCP](../../src/gnn/mcp/README.md) | `gnn = gnn.cli:main` is the only packaged console script. Select the HTTP surface explicitly: `gnn serve --surface runs` starts `gnn.api.app`, `--surface jobs` starts `gnn.api.server`, and `--surface both` runs the jobs surface on port+1. Both factories install the same `gnn.api.responses` envelopes and report `gnn.__version__` as their version. |

## Importer conformance

A repository that applies GNN records the upstream revision it consumes in a pin
file and keeps `*.gnn.md` specifications. The installed distribution ships the
reader for both, so a consumer checks its own checkout with GNN's own code:

```bash
python -m gnn.importers check --repo . --expected-tag v6.0.0 \
  --expected-commit fe5f9cc0d717e71e3855e0029843da4cc98ef3d4 --json
```

It normalizes the pin shapes in use (`commit`/`revision`, `tag`/`release`, the
pin-file locations), reads the specifications the pin declares or discovers
them, and validates each at the compliance level — the normative section
contract, not just a parse. Findings carry stable codes (`pin-missing`,
`pin-commit-mismatch`, `pin-tag-mismatch`, `spec-missing`, `spec-invalid`,
`spec-typecheck-failed` with `--typecheck`,
`pin-schema-unversioned`, and the warning `spec-version-unknown` when
`## GNNVersionAndFlags` declares a version other than `GNN v1`, `v1.0` or `v1.1`)
and `--json` emits the whole report. The canonical pin
schema is `gnn-importer-pin/v1`; pins written before the schema are read and reported, never
rewritten.

A repository without a pin file may pin GNN as a package dependency instead: a
`[tool.uv.sources]` or Poetry git table with `rev = "<40-character commit>"`, or a
PEP 508 `name @ git+https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation@<commit>`
requirement in `pyproject.toml`. The report then names `pyproject.toml` with
`kind: "dependency"`. A dependency records a revision, not a release, so an expected
tag is satisfied only when the expected commit is also given and matches. A GNN
source with only a branch or tag is `pin-unreadable`, and a short revision is
`pin-commit-shape`. A pin file still takes precedence; a dependency that names a
different commit is `pin-conflict`. Name the specifications with
`[tool.gnn] spec_files = ["models/a.md"]` (same rules as a pin file's `spec_files`);
without it the reader discovers `*.gnn.md`.
Add `--require-pointer` where the consumer declares a `.github/GNN.md` pointer.
Use `--workflow` and `--job` to verify its exact workflow path and job key
against values you expect. A passing report checks declarations and model
conformance. Native execution and independent source admission have their own
checks. Pins that omit a repository identity remain supported. A present, non-null
repository declaration that fails normalization is a `pin-unreadable` error,
never an omitted value that can bypass the repository comparison.

A consumer that reads individual models out of process can request one
`gnn-model-record/v1` record per file (`python -m gnn.model_record FILE`): the
parser view, extraction, model kinds and both gates in one deterministic
document. See [model records](interop_api.md#model-records-and-model-kinds) and
[reading with an exact public release](interop_api.md#read-with-a-pinned-release).
A consumer that only reads models needs PyYAML and defusedxml (plus NumPy for
continuous models); see the [reader install profile](interop_api.md#reader-install-profile).
`python -m gnn.capabilities` (or `gnn capabilities --json`) reports the formats,
frameworks, model kinds each framework admits, extension sections and contract
versions of the installation; see
[capability manifest](interop_api.md#capability-manifest).

The estate-wide view is [the downstream registry](../downstream/README.md) and
its machine-readable mirror
[importers.json](../downstream/importers.json). `scripts/check_importer_registry.py`
checks prose parity, local tag resolution, rewritten release tags, immutable
release links and the tracked source manifest offline. `--online` re-reads origin and reports drift.

### Frozen pre-import resources

The standalone [bootstrap](../../interop/gnn_bootstrap.py),
[v5.0.3 source manifest](../../interop/v5.0.3-source-manifest.json) and
[v5.1.0 source manifest](../../interop/v5.1.0-source-manifest.json),
[v5.2.0 source manifest](../../interop/v5.2.0-source-manifest.json),
[v5.2.1 source manifest](../../interop/v5.2.1-source-manifest.json),
[v5.3.0 source manifest](../../interop/v5.3.0-source-manifest.json),
[v5.4.0 source manifest](../../interop/v5.4.0-source-manifest.json),
[v5.4.1 source manifest](../../interop/v5.4.1-source-manifest.json),
[v6.0.0 source manifest](../../interop/v6.0.0-source-manifest.json) and
[v6.0.0 source manifest for `fe5f9cc0`](../../interop/v6.0.0-fe5f9cc0-source-manifest.json) are
consumer source-guard resources, not a replacement for the canonical installed
`gnn.importers` module. The manifests retain their originally qualified bytes;
the current bootstrap strictly parses GitHub origins. Use a qualified immutable
source commit, never a moving branch or invented release asset.

| Resource | SHA-256 |
| --- | --- |
| `interop/gnn_bootstrap.py` | `0f3b31109801c3decf3fd3c5803743cececaf0b1bdfd8c0f47d8211edad9d0f9` |
| `interop/v5.0.3-source-manifest.json` | `17a35bb2114e76a38119128d290d12377cb641652d70788000482366dca0a14a` |
| `interop/v5.1.0-source-manifest.json` | `43b33c0b2b40386afa3f306fec4cc13bc1fd7c3b570fbf11d5008bad5c8e6b51` |
| `interop/v5.2.0-source-manifest.json` | `74fe9edcefe7ef4c6fcdd56934bbcf5230bfef7eeab747836a0a016e64a8659b` |
| `interop/v5.2.1-source-manifest.json` | `bbe4899b6c89b89bdb1f2be13c1200cca896c3dec3daaeff908709996f52ff9a` |
| `interop/v5.3.0-source-manifest.json` | `d988e5828d013dcb29b38abacca62e3a15228d4fcb259fda92d82db4b0e34f37` |
| `interop/v5.4.0-source-manifest.json` | `aa843ab98c383d08788c7372bc5fc50131c32d2ba58964154ace656489eee193` |
| `interop/v5.4.1-source-manifest.json` | `6b6063e2e97df281ea19c7027921f1cead905ce18bd5ba6fc8ef32e3c8276a0f` |
| `interop/v6.0.0-source-manifest.json` | `2913aceadb5d3396b718cef1f4185bd9e0eff4fd85c141167a4ec3cfbc1e5d03` |
| `interop/v6.0.0-fe5f9cc0-source-manifest.json` | `1b11d90e06f1580e8a99b276fd5861ddb5b3c73d80bdd4352d2f3543ec5335b7` |

Bare `org/repo` identities are valid pin metadata, not installed VCS URLs.
Installed origin records must name an exact GitHub HTTP(S), Git SSH or SCP
origin, with the complete repository path and no credentials, port, query,
fragment or extra path. HTTP metadata matching is not transport authentication.
Historical delivery `66d491f86895443cf588011cc6f40c37b8bae8fd` retains the
separate `f638d4c01fe7de31e43d793e59bf382d0c3d1a82f365c59238334a2b40adfb37`
bootstrap and its observed direct-source/genuine-GitHub-URL proof scope; these
immutable bytes and the historical source manifests retain their original bytes.

The v5.0.3 manifest binds all 1,225 package files at
`8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1`; the v5.1.0 manifest binds all
1,232 package files at `75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`.
The [released v5.2.0 manifest](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/3af3c273f36c568a687d4bd5cd146ae1cbe71ea8/v5.2.0-source-manifest.json) binds 1,254
package files at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464`.
The [released v5.2.1 manifest](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/b0e32a9d20bf1bb973c70a1cdc30beb88fd758d7/v5.2.1-source-manifest.json)
binds 1,254 package files at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca`.
The [released v5.3.0 manifest](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/854c4d8831c69bcf7be03c62bc3454c9f7be3147/v5.3.0-source-manifest.json)
binds 1,256 package files at `8db7dab691a9707854f7aa9622b3e2c269383332`.
The [released v5.4.0 manifest](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/e0ea668cb11c2d941675c24f2c91a91368258901/v5.4.0-source-manifest.json)
binds 1,256 package files at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436`; it differs from v5.3.0 only in
`src/gnn/__init__.py` and `src/gnn/gui/oxdraw/README.md`.
The [released v5.4.1 manifest](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/2d8e29898f45cfbea367eb347f7f4a059b439b19/v5.4.1-source-manifest.json)
binds 1,256 package files at `1b21e17a2f0b70857d8dfbdd65ee5fe7f015ae91`; it differs from v5.4.0 only in
`src/gnn/__init__.py` and `src/gnn/cli/handlers_library.py`.
The [released v6.0.0 manifest](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/e9fc507386259a6d04f45ae0e1e5991d0b0cec28/v6.0.0-source-manifest.json)
binds 1,281 package files at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.
The [v6.0.0 manifest for the current commit](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/56024aa2ba7a07864eb9c985df2d23dc1914392d/interop/v6.0.0-fe5f9cc0-source-manifest.json)
binds the same 1,281 package files at `fe5f9cc0d717e71e3855e0029843da4cc98ef3d4`.
Except for that one, the copies in `interop/` are byte-identical to the files
published on the `release-assets/<tag>` tags.
Select the manifest matching the consumer's original pin; in particular, the
v5.1.0 manifest does not admit a v5.0.3 consumer. Use the qualified manifest and the consumer's declared pin to check the
installation.
A manifest is produced only by the bootstrap's `source-manifest` command
from an independently qualified exact-revision package: `--package-root`,
its `--commit` and each guarded `--verdict-module`.
Verify the independently trusted bootstrap digest, then compile and
execute those exact checked bytes before **any** `gnn` import. Bind the frozen
manifest bytes and digest, and keep `qualified_source` around the actual
parser/verdict imports and execution, not just an earlier static check.

The retained qualification covers complete Git-source content and guarded
syntax verdicts. It does not establish installed-wheel identity, dependency
integrity, scientific semantics, publication consent or a native simulation
result. Installed mode still requires its genuine matching Git origin and
complete content; an installed-admission failure does not authorize a source
fallback. Consumers retain their own runtime and acceptance obligations.

Known API limitation of these frozen bytes: when `check_importer()` runs inside
an externally managed `qualified_source()` context, its top-level `qualified`
flag remains false after successful context exit. The shared guard receipt
does finalize after exit. The retained qualification demonstrates direct parser
execution within the guard, not finalized qualification through this nested-report
API. A code repair requires a separately reviewed resource identity; do not
replace these immutable bytes or silently rebind their digest.

These GNN resources follow the repository licensing in [NOTICE](../../NOTICE)
and [REUSE.toml](../../REUSE.toml): Apache-2.0 for code and CC BY 4.0 for
documentation, from GNN 5.4.0. Copies published with releases up to and
including 5.3.0 keep the CC BY-NC-SA 4.0 terms they were released under.

### Commits before the history rewrite

The history of this repository was rewritten on 24 December 2026 (Pacific
time). Every release tag moved to a new commit. The files did not change: for
each release below, the former and the current commit name the same Git tree.

| Release | Former commit | Current commit |
| --- | --- | --- |
| v5.0.3 | `8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1` | `f270c3740a0435912ab75ea94544b441d6ad3565` |
| v5.1.0 | `75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf` | `de4cccecd8987fd845d21a30bc713083ce433216` |
| v5.2.0 | `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` | `f4baf6b12bf9903e3c6e3ccc996fa7310f7e6f95` |
| v5.2.1 | `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` | `a3cf9e497a6fe91227b3236e0d16c70f4266d410` |
| v5.3.0 | `8db7dab691a9707854f7aa9622b3e2c269383332` | `86fbf1fa4b7578f6789fbbbacab8541833c18c5d` |
| v5.4.0 | `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` | `0d8e95437c3dcce66407e184fa0cc5d8a31070e9` |
| v5.4.1 | `1b21e17a2f0b70857d8dfbdd65ee5fe7f015ae91` | `5e1ec9cee80aefd0881f6b1822bdd81a95d050f3` |
| v6.0.0 | `574a43ed25670d52e1e6c0a8418ab25cb2f47041` | `fe5f9cc0d717e71e3855e0029843da4cc98ef3d4` |
| v2026.12.12 | `2bb42d5b8acc5ccb20709aa83c9f7832933bbfd5` | `20989d4af4b57e8afcce95bf1106c8ccf980c253` |

New pins name the current commit. A manifest names one commit, so a consumer
that checks installed files moves its pin and its manifest together. For v6.0.0
use `interop/v6.0.0-fe5f9cc0-source-manifest.json`. Receipts, changelogs
and published papers keep the commit they recorded.
[importers.json](../downstream/importers.json) holds the same table with the
trees under `rewritten_tags`, and `scripts/check_importer_registry.py` compares
it with the tags of the checkout.

Three untagged commits that other repositories name also moved:
`9c8c9a21732c0e705ae64fae0972fb0f836e4676` is now
`5f1c4bff16f1cb36b22dc3f9869732fcd43f6a0a`,
`aaf21d3273f60a667bf3f11fd14bc461f253823a` is now
`6b0ced3f4dab73dd6a6aa40ffc34dbaab9a81831`, and
`84d551bb293f9749dcf01dc8b31162bdd1abbb54` is now
`fa2562186e62a7ec8061a18c09edf4bf2ea776d7`.

### Local registry validation

`scripts/check_importer_registry.py --repo` (with `--name` giving that
checkout's registry row) delegates to the frozen bootstrap
in a fresh target process selected with `--importer-python`. It compares the
checkout with that member row's own pin, not the registry's general upstream
release. Supply `--source-manifest` and its independently trusted
`--source-manifest-sha256`; missing inputs refuse validation rather than using
the registry process's already imported GNN package.

The default `--origin-mode installed` requires genuine installed Git-origin
and complete-content admission. Explicit `--origin-mode source` additionally
requires `--package-root`; that deliberate source selection never serves as
an automatic fallback from failed installed admission. A package-specific
finder selects only `gnn`, without exposing its unadmitted parent directory
to unrelated or deferred standard-library imports. The child checks the
bootstrap digest and executes those exact bytes before importing GNN. A
nonempty successful verdict must carry finalized qualification. Child verdicts
must agree with their error findings; malformed replies and changed source
fail closed.

The canonical pin reader also refuses duplicate identity keys, conflicting
aliases and unsafe or symlinked specification paths. An explicit empty
`spec_files` list remains authoritative; only an absent declaration enables
discovery. Neither these checks nor registry declarations establish scientific
semantics or current hosted success. A repository that keeps deliberately
invalid models (negative fixtures or mutation tests) next to its conforming
specifications declares `spec_files`; otherwise discovery validates the
fixtures as if they were models.

### Conformance job

GitHub Actions is disabled org-wide, so hosted conformance jobs do not run and
a hosted job is not current evidence. The evidence for an adoption is a local
run on the exact commit against the repository's own checkout:

```bash
python -m gnn.importers check --repo <repo> --expected-tag <tag> \
  --expected-commit <sha> --require-pointer
```

Add `--typecheck` when the registry row's `kind` is `spec`. Record the command
and its result in the adoption PR. A row's `conformance.local_arm` names the
local gate that already runs this check; rows without one use the canonical
reader command above.

The organization's reusable workflow
[`gnn-conformance.yml`](https://github.com/ActiveInferenceInstitute/.github/blob/main/.github/workflows/gnn-conformance.yml)
stays the documented path for when Actions returns: it installs an exact GNN
commit in an isolated runtime and publishes the `gnn conformance (pinned)`
context. Call it with the 40-hex `revision` and `tag` from the repository's pin
and its `conformance-command`, instead of maintaining a copy of the job.

### Downstream canary before a release

GNN's own corpus does not use every notation form downstream repositories use.
Before tagging a release, run `scripts/downstream_canary.py` (its module
docstring and `-h` give the arguments). It takes a directory of downstream
checkouts (`<repo>` or `PUBLIC/<repo>`), the `src/` tree of the last release
(for example from `git archive v6.0.0 src`) and the candidate `src/` tree.
For every active registry row it runs `gnn.importers check --typecheck --json`
with each tree and lists the findings that appear or disappear (diagnostic
code and specification path; message wording is ignored). Nothing is fetched,
and the pin is not compared against a release, so the diff shows behaviour
changes only. Every new error needs a decision before release: a fix, or a
documented change plus a request to the affected repository. In strict mode
the script exits 1 when a repository gains an error.

## Ownership boundaries

GNN declares its own typed models, artifacts and identifiers. It does not copy
another project's catalogues, invent identifiers inside them, or declare a runtime
bridge merely because an owner exists elsewhere. The linked guides keep GNN's local
types and artifacts distinct from surfaces owned by other projects.

Integration gaps are tracked as code-grounded backlog rows with acceptance probes in
[TO-DO.md](../../TO-DO.md). There is also no live container deployment, sensor stream
or cluster operator behind the v3 orchestration declarations: the
[v3 contracts](../pipeline/v3_orchestration.md) produce and validate plans and durable
manifests only.

## Verification

Run [`./run.sh gates`](../../run.sh) from the repository root for
[local merge qualification](../../CONTRIBUTING.md#local-merge-qualification).
Maintained documentation links and anchors are checked by:

```bash
uv run --frozen --no-sync python docs/development/docs_audit.py --strict --check-anchors --no-write
```
