# Cross-repo custody: the FEP_Formal and GEO_INFER pairing contracts (GNN-04)

This is the canonical statement of GNN's cross-repo custody obligations. The
GNN checks exact source revisions for the FEP_Formal bridge pair and provides a
GitHub Actions workflow that runs those checks. GEO_INFER uses a reciprocal
mechanism for this repository through its
`.github/workflows/gnn-interchange.yml` workflow with pin file
`.github/gnn-pair.json`. The GEO_INFER direction (GEO_INFER pinning GNN) is
covered in the mirror-image section below.

<a id="current-source-qualification-for-gnn-50x"></a>

## Current-source qualification

Current-source qualification checks one exact GNN candidate tree against the
FEP_Formal revision in `.github/fep-lean-pair.json`. The runtime custody runner
receives both checkouts and their exact revisions. The GitHub Actions workflow
can collect this evidence on version tags and manual dispatch. The same runner
executes directly from the checkouts and can qualify the pair independently of
GitHub Actions availability.

GNN owns its implementation source. The bridge's GNN owner roster binds only
the declared notation contract: `pyproject.toml`, `uv.lock`, `src/gnn/main.py`,
`docs/gnn/gnn_syntax.md`, `src/gnn/pipeline/step_registry.py` and the mirrored
`docs/other/fep_lean/bridge-contract.md`. Other `src/gnn/**/*.py` implementation
files are not owners, so editing them does not re-drift the pair; emitted
documents are re-verified at run time by `emit --check`.

Current pair qualification requires a reviewed companion pin, successful strict bridge
and current-Q7 source checks, fresh separately validated native evidence and
the repository/release gates described below. Until those checks finish, any
current-pair or publication claim remains unqualified. The runner's source
checks retain `native_claim_ready: false`; numerical witnesses and frontend
displays do not establish native proof or generated-runner execution.

<a id="fixed-baseline-for-gnn-421"></a>

## Historical fixed baseline for GNN 4.2.1 and 4.3.0

GNN 4.2.1 and 4.3.0 used a bounded compatibility policy against the FEP_Formal
revision accepted with GNN 4.2.0. Its exact 4.3.0 policy bytes are preserved in
[`fep_4_3_0_baseline.json`](../releases/fep_4_3_0_baseline.json). This archival
record is not an active workflow input; `.github/fep-release-baseline.json`
is absent in the current release tree.

The historical workflow checked both the accepted GNN scientific baseline and
the current release. The declared delta allowed only canonical package-version
replacements and the reviewed frozen lock. Owner additions, deletions,
scientific changes, unrelated metadata changes and unreviewed locks were
rejected. Historical receipts retained both GNN revisions, companion and owner
hashes, the approved delta and `current_pair_synchronized: false`.

A passing historical fixed-baseline run established release compatibility with
that accepted scientific baseline. It did not establish full synchronization,
a fresh formal proof or current-release Q7 native compilation. Historical
native and publication receipts retain their original source epochs. Runtime
validation and mutation controls for these retained fixtures remain available;
the active current-source workflow cannot use the archived policy to admit a
new release.

## What is pinned

`.github/fep-lean-pair.json` records the reviewed companion revision — the
`ActiveInferenceInstitute/fep_formal` repository and a full 40-hex SHA from its
main branch that the GNN contract was checked against. That file is the live source of truth
for the current pin; read it directly. This doc deliberately quotes no SHA,
so it cannot go stale the way a quoted pin does.

In the mirror direction, GEO_INFER pins GNN from its own checkout via its
`.github/gnn-pair.json` (see [GEO_INFER direction](#geo_infer-direction)).

## What runs

The direct and hosted executions follow the same
[paired workflow](../../.github/workflows/fep-lean-paired-revision.yml) steps.

1. Reads and validates the pin (known repository slug, 40-hex revision).
2. Checks out FEP_Formal at exactly the pinned SHA.
3. Records both checkout revisions and the pin file. Retain successful and
   failed attempts at separate paths, including the exact commands and outputs.
4. Installs each Python 3.12/3.14 row once with `uv sync --frozen`, explicit
   `UV_PYTHON` and `UV_PROJECT_ENVIRONMENT`. Every subsequent invocation uses
   a frozen, no-sync uv command and explicit row Python. Use the exact uv version
   from the pinned FEP_Formal checkout's `pyproject.toml`.
   Unqualified `uv run` can select the companion's local `.python-version`
   and replace the installed environment; the matrix label alone is not
   execution evidence.
5. Runs FEP_Formal's **read-only** bridge surface against this GNN checkout:

   - `fep-formal bridge status --gnn-root <gnn checkout>`
   - `fep-formal bridge emit --check --model finite --gnn-root <gnn>`
   - `fep-formal bridge emit --check --model continuous --gnn-root <gnn>`

   `status` and `emit --check` never write: they compare source bytes and
   emitted-document digests only.

The [runtime runner](../../.github/fep_paired_runtime.py)
calls the installed canonical `fep_formal.cli.main` in the inspected Python
process, with deprecated-layout compatibility for older pinned checkouts.
It records the requested and actual major/minor, full interpreter version,
executable and prefix, virtual-environment inode, interpreter/link identity,
`pyvenv.cfg`, both source revisions, lock hashes and tracked-file hashes.
The installed baseline must remain identical before and after each command.
All prior successful receipts and bridge-output digests are checked at the
next stage and again at the final stage; missing, changed, failed or
mislabelled evidence fails closed. Imports must come from the pinned FEP
source tree. JSON bridge outputs and additive failure receipts are retained
without replacing earlier evidence. `native_claim_ready` stays `false`.

The [focused controls](../../.github/test_fep_paired_runtime.py) run real
subprocesses, virtual environments and temporary Git repositories, retaining
their fixture paths. They reject wrong interpreters/environments, replacement
or modified environments, source revision/byte drift, changes during execution,
nonzero CLI exits, missing/wrong receipts and changed output bytes. The fixture
CLI checks the custody mechanism. The subsequent paired stages execute the
actual pinned bridge. Run the controls with Python 3.12 or 3.14 and place
`TMPDIR` on the storage volume being qualified.

The Python 3.14 row then runs the pinned Q7 verifier's read-only
`source_snapshot` against the same GNN checkout. It requires all five prior
runtime receipts, checks current render provenance, input/fixture equality,
owner maps, scaffold and generated-manifest freshness, and preserves the same
installed-environment and tracked-source baseline before and after execution.
The source snapshot and failure diagnostics are retained with the pair receipts.
This closes the gap where a source-pin/emission refresh could leave Q7's current
render metadata stale while ordinary bridge status and emission checks passed.
The Q7 parser accepts CPython 3.14; the 3.12 bridge compatibility row remains.
This additional gate performs no Lean compilation or generated-runner execution
and keeps `native_claim_ready: false`.

To run the executable stages directly, set `GNN_ROOT` and `FEP_ROOT` to the
absolute clean checkout paths, `GNN_REVISION` and `FEP_REVISION` to their full
SHAs, and `PAIR_OUTPUT` to an unused absolute directory outside both checkouts.
Read `FEP_REVISION` from the GNN checkout's committed pin and confirm both
checkout revisions before installing. Use the pinned FEP uv and keep a
separate environment and receipt directory for each Python row.

Use the paired runtime's installed, status, finite, continuous and final
stages in each frozen interpreter. Run q7-source after final in the Python
3.14 environment. Each stage receives the expected Python row, installed
environment path, both checkout roots and commits, and its row's receipt
directory. Keep the original pair pin with the receipts. The
[paired runtime entry point](../../.github/fep_paired_runtime.py) describes
its arguments and the [workflow](../../.github/workflows/fep-lean-paired-revision.yml)
shows the same executable sequence.

The checks must pass at release time. Source drift requires a joint re-pin.
Retain hosted observations separately when available, including any observed
failures and their resolution. Follow the
[release procedure](../releases/README.md#repeatable-release-qualification) for
the acceptance and publication of the final evidence.

## What happens when a companion advances?

Suppose the FEP drawing code changes, but the GNN grammar and all five
other GNN contract files are identical. The pinned commit can still be an
ancestor of the new FEP revision. Checking those six files alone misses
the change. The [freshness check](../../.github/workflows/pair-pin-freshness.yml)
examines both sets of files declared by the FEP source pin at the tip
of its default branch.

A dependency update can change only `uv.lock` and leave both model laws
unchanged. The old source digest still fails. On pull requests to main,
the workflow selects the six bound GNN paths, the two pair pins, its own
file and the checker. When a companion changes the owner list, compare it
with the workflow paths. The nightly run still catches companion changes
made without a GNN pull request. Tag and manual runs remain available.

To reproduce the FEP comparison from the GNN root, use a complete
local FEP history and a separate receipt directory.

```bash
fep=../fep_formal
python3 scripts/check_pair_pin_freshness.py \
  --check .github/fep-lean-pair.json "$fep" \
  --source-pin "$fep/specs/gnn-bridge-w2-source-custody/source-pin.json" \
  --gnn-root . --receipts-dir output/pair-review
```

The JSON receipt reports GNN under `content` and FEP under `fep_content`.
The `behind` count describes history. A digest mismatch on either side
returns exit code 2, even at zero lag. Review changed files before
recomputing digests. Omitting `--source-pin` checks ancestry alone.
The FEP bridge separately checks which files belong in the manifest,
recomputes document signatures and compares the two contract texts.
A fresh source check leaves the native proof and runtime checks below
as separate obligations.

## Who bumps the pin

Pin updates coordinate source pins in FEP_Formal:

- **GNN side**: changing the GNN contract files that the bridge's source
  binding covers (the owner roster above) requires a paired commit on
  FEP_Formal (per its FEP-EVIDENCE-CURRENT policy) that re-records digests
  against the new GNN state; the GNN-side PR then bumps
  `.github/fep-lean-pair.json` to the new FEP_Formal revision in the same
  change set. Editing a non-owner `src/gnn/**/*.py` implementation file
  requires no re-pin.
- **FEP_Formal side**: when FEP_Formal main moves, this repository's pin is
  updated to the new reviewed FEP_Formal SHA together with any GNN-side source
  changes the new pin requires.

A green run therefore certifies agreement between two specific, named
revisions — never a floating main.

<a id="what-the-workflow-proves-and-does-not-prove"></a>

## Scope of the paired source checks

A passing current-source run is a **drift-detection** result. It establishes that the pinned
FEP_Formal checkout and this GNN checkout still agree on the bridge's source
binding (the declared contract owner roster and its content digests),
finite/continuous freshness, the syntax surface, the contract mirror, and the
formal projection with no drift.

The bridge compares symbols and constructs across the two repositories.
Correspondence of notation is a documentation-level statement. Formal claims
require the separately validated native Lean receipt and inherit the precise
theorem and toolchain scope of that receipt.

## Closeout ordering (canonical)

Changes touching files the bridge's source binding covers close out in this
order. The [historical fixed-baseline policy](#fixed-baseline-for-gnn-421) does
not exempt a current release from this sequence:

1. **All content edits land first** — never after the ritual. Any later edit
   to a contract owner file re-drifts the pair.
2. **Manuscript/token ritual** (when manuscript inputs changed): follow the
   SC-22 ritual in the `scripts/z_generate_manuscript_variables.py` module
   docstring. Regenerate the token map, rebuild figures, run the template's
   `stage_03_render`, prepare the evidence, and run `stage_04_validate`.
   Record custody after validation and commit the regenerated publication
   and evidence. Run the local repository gates for committed custody,
   the token map, and hydrated prose. `local-gates.yml` collects the same
   categories of evidence on PRs where Actions is available.
   Run the ritual only at the final content state and **never amend a commit
   after recording**: the recorded manifest's `counts_describe_commit` cites
   the commit it was produced at, and amending afterwards orphans that
   reference (a phantom commit in published provenance) while the next
   hydration computes different counts, re-drifting the chain.
   If the new GNN revision is not remotely reachable, publish the committed
   source/artifact branch and open a draft PR before the companion re-pin.
   The companion maintainers must be able to fetch and inspect that exact
   committed GNN state. Keep main publication pending and make no further
   owner-file edits after this source/artifact freeze.
3. **FEP_Formal bridge and current-Q7 re-pin**: bridge pin → emit
   `--refresh-digests` → emit `--check` (finite + continuous) → canonical Q7
   `refresh_render.py` against that exact GNN checkout → Q7 probe generation
   and `--check` → fresh current Q7 native compilation and retained-check validation at a new
   receipt path → PR → merge on the FEP_Formal side. Include the current fixture,
   render provenance and generated manifest; ordinary bridge checks alone do
   not validate these derived inputs. Preserve historical native receipts and
   the reviewed runner/scaffold constraints. Do not hand-edit their hashes or
   promote an earlier native receipt to the new source pair.
4. **GNN pin bump as the FINAL commit**: bump `.github/fep-lean-pair.json` to
   the new reviewed FEP_Formal revision in the final commit, then push that final
   revision. The earlier draft-branch publication only supplies the fetchable
   source revision. Before merging to GNN main, run the final paired source and
   repository gates and independently validate the retained native receipt
   against the reviewed companion source and unchanged owner digests. After the
   bump merges, re-verify the `fep_formal` row in the
   [downstream registry](../downstream/README.md) against the new pair (commit
   and hash set): the row records the pair this procedure just moved.

Ledger mentions of this discipline (e.g. the "paired-repin discipline" row in
`TO-DO.md`) defer to this section.

## GEO_INFER direction

GEO_INFER pins GNN from its side via its `.github/gnn-pair.json`, and its
paired interchange CI (`.github/workflows/gnn-interchange.yml` in the
GEO_INFER checkout) checks out GNN at exactly that pinned revision. Bumping
that pin is a reviewed companion-revision decision and follows the same
re-pin discipline in mirror image: GNN content edits land first, then the
GEO_INFER-side PR updates its pin to the new reviewed GNN revision. When that
bump lands, re-verify the GEO_INFER row in the
[downstream registry](../downstream/README.md) the same way.

## Native Lean export control

Use the Lean executable named by the pinned FEP_Formal toolchain and a
checkout that contains the commit in [the pair pin](../../.github/fep-lean-pair.json).
Run the focused test with both paths set:

```bash
GNN_TEST_NATIVE_LEAN="$LEAN_EXECUTABLE" GNN_TEST_FEP_ROOT="$FEP_ROOT" \
  uv run --frozen --no-sync python -m pytest -q --no-cov -m toolchain \
  tests/gnn/test_lean_serializer.py
```

The test reads the exact pinned typed-AST source from Git and compiles it with
Lean. It checks the emitted finite model's name and dimensions from the Lean
body. A changed body dimension fails the native check even when the embedded
JSON still reparses to the original model. A changed JSON model name affects
the snapshot reader while the native checks still pass. This fixture qualifies
those two syntax properties. Inference and theorem evidence have their own
qualification procedures.

## Related

- [GEO_INFER paired interchange (GNN-side docs)](geo_infer_2026_09.md)
- FEP_Formal bridge contract (GNN-side docs): `docs/other/fep_lean/bridge-contract.md`
