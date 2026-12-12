# GNN release management

Use this page for publication, [TO-DO.md](../../TO-DO.md) for future scope, and
[VERSION_MAP.md](../VERSION_MAP.md) for the compact release history.

## Release Management

New releases use the UTC [calendar version](../VERSION_MAP.md#calendar-versioning).
Use the PEP 440 spelling for package metadata and the padded date for the
Git tag. Compare the changelog and stable contracts before updating a consumer.
A roadmap target does not establish publication.
The accepted Git tag and directly verified public assets define each release.

## Quick Navigation

- [Repeatable release qualification](#repeatable-release-qualification)
- [Canonical manuscript and companion order](../development/fep_lean_paired_revision.md#closeout-ordering-canonical)
- [Current workflow roster](../../.github/workflows/README.md)
- [Exact-version archive and DOI procedure](exact_version_archival.md)
- [Testing](../testing/README.md), [security](../security/README.md), [agent guide](AGENTS.md)

## Repeatable release qualification

The package version is owned by `pyproject.toml` and mirrored by
`gnn.__version__`, the frozen lock and citation metadata. Work from an isolated
candidate checkout. Finish the release notes and source changes before the
[manuscript and companion closeout](../development/fep_lean_paired_revision.md#closeout-ordering-canonical).
Review the current [downstream registry](../downstream/README.md) against its
origins and exercise consumer upgrades against the candidate in isolated copies.

### Qualify the candidate

Run `just release-preflight` with the pinned uv version and run `./run.sh gates`
on the final clean candidate. Keep the successful command output and full source
revision. Generate the PDF, HTML and slides with the pinned Template, validate
them and independently rerender the accepted inputs. Record the actual results
for the native backends changed in the release and for paired consumer contracts.
Where a native receipt was produced from a separate source checkpoint, verify the
declared owner files and artifact hashes against the candidate. Preserve the
original producer commit and receipt bytes.

GNN records the [manuscript custody manifest](receipts/manuscript_render_manifest.json)
after Template Stage 04. Commit it alongside the rendered publication and
the native evidence files under `output/`.

Verify the reciprocal FEP commit, the strict bridge and the native Q7 evidence
under [the paired source contract](../development/fep_lean_paired_revision.md).
The archived 4.2.1 and 4.3.0 [fixed-baseline policy](../development/fep_lean_paired_revision.md#fixed-baseline-for-gnn-421)
documents those releases. Each new pair needs its own current evidence.

Hosted workflows provide additional coverage and can run the same checks. The
release decision uses retained, source-bound evidence from an available
runner or maintainer workstation. List the tested operating systems, Python
versions, native runtimes and installed profiles in the release evidence.
Report any untested platform and any failing check that affects the qualified
scope. An incomplete or failed check in that scope blocks publication.

### Observe hosted workflows

Use the [workflow collector](../../.github/release_gate.py) to record hosted
runs for one source revision, ref and event. Run this read-only observation from
the exact commit on public main.

```sh
receipt_dir=$(mktemp -d)
python .github/release_gate.py \
  --revision "$(git rev-parse HEAD)" \
  --ref main \
  --event workflow_dispatch \
  --output "$receipt_dir/main-workflows.json"
```

Pass a fresh `--output` path in an existing directory for each observation. A
completed observation writes its JSON receipt and exits `1` unless every hosted
workflow passed. Retain that receipt alongside direct qualification evidence.

Add `--dispatch-missing` to the main command to submit active workflows that
lack a visible run. For a tag observation, pass the version tag to `--ref`, its
peeled commit SHA to `--revision`, and `push` to `--event`.

### Publish and verify the release

1. Merge the qualified PR normally. Verify the accepted main commit has exactly
   the reviewed Git tree and preserves the producer ancestry. Check out that
   commit in a clean worktree.
2. Build the ordinary wheel and sdist with the pinned uv and build requirements.
   Rebuild a wheel from the sdist and verify its bytes, distribution metadata
   and wheel RECORD with [the distribution checker](../../scripts/check_distribution_artifacts.py).
   Install both distributions in clean environments outside the checkout and
   retain the [installed acceptance receipts](../../scripts/run_installed_platform_acceptance.py).
3. Assemble a release bundle with the wheel, sdist, rendered manuscript, release qualification record, exact companion revision and
   reviewed importer resources. Generate the complete source manifest from the
   qualified package and bind it to the accepted Git commit. Include the
   [standalone bootstrap](../../interop/gnn_bootstrap.py) from that same tree.
   For the expanded download set, add all three archives and record their
   lowercase SHA-256 digests in the `additional_downloads` object of
   `release-qualification.json`. Use `GNN-<tag>-offline-web.zip`,
   `GNN-<tag>-web.tar.gz` and `GNN-<tag>-source-<sha8>.tar.gz`, where
   `<tag>` includes the leading v and `<sha8>` is the first eight characters
   of the release commit. Omit the object for the six-file bundle. The checker
   verifies archive identity against the receipt. Review the contents and
   provenance separately.
4. Run the [release bundle checker](../../scripts/check_release_bundle.py) to
   record and verify the checksum list. Create the annotated version tag at the
   exact accepted main commit. Read the tag back and verify the peeled commit.
5. Create a GitHub draft release for the verified tag. Attach the bundle or
   publish it in a separate public Git commit containing the verified files.
   For Git delivery, link every file at its full bundle commit in the draft
   release notes. A separate annotated `release-assets/<version-tag>` tag can
   retain that commit. The version tag identifies the accepted software commit.
   Download the files to a new directory and compare them with the local bundle.
   Publish the draft, then verify the public tag, release record and downloaded
   bytes again. Advance consumer pins after these checks pass.

GitHub Releases is the distribution channel. PyPI and exact-version archival
have separate destinations and publication receipts. [Exact-version archival](exact_version_archival.md)

## Software 4.2.0 release record

The [v4.2.0 release](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v4.2.0)
owns its exact tag, accepted source, hosted checks and downloaded asset receipts.
Version metadata alone does not establish publication. It includes RxInfer 6.1,
current compatible dependencies, direct-script startup without stdlib module
shadowing, aiohttp/Pillow repairs and the repeatable
qualification procedure above. Python, Gradio/Pillow and scientific backend
exceptions retain the scopes documented in README and CHANGELOG. PyPI and
separate distribution archival require independent publication evidence.

## Historical software 4.1.0 release record

The [v4.1.0 release](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v4.1.0) is the authoritative record of its
tag/source/checks and ordinary wheel, sdist, manuscript, verification records
and [checksums](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/download/v4.1.0/SHA256SUMS).
Acceptance requires actual terminal gates and directly downloaded asset parity;
version metadata alone does not establish publication.
The manuscript authored epoch and historical release artifacts retain their
original identities. Exact-version archival follows the
[archive procedure](exact_version_archival.md) and its own public DOI/hash evidence.

## GNN 4.0.1 publication (historical)

[v4.0.1](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v4.0.1) was published on 2026-10-07 from
`17c72cf0f98d7d3bbf0159d1b1cce8c77c4e4daf`. Its
[publication receipt](../development/gnn_4_0_1_post_publication.json) records
normal companion integration, the annotated tag, exact hosted checks, zero open
issues and enabled Dependabot/CodeQL alerts, and ten directly verified assets.
The immutable release PDF retains its authored date; current main publication
metadata is renewed separately. No PyPI upload was performed. The subsequent
[exact 4.0.1 source archive](https://doi.org/10.5281/zenodo.23222085) has
[verified source/manuscript parity](../development/zenodo_4_0_1_exact_source_archive.json);
separately attached distribution-asset archival remains pending under the
[exact-version procedure](exact_version_archival.md).

## GNN 4.0.0 publication (historical)

[v4.0.0](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v4.0.0)
was published on 2026-10-07 from `1bc3a76eccccb2cc5ce8601770714075b3ec48db`.
The [publication receipt](../development/gnn_4_0_0_post_publication.json) records
normal companion merges, the annotated tag, exact checks and downloaded asset
hashes. The manuscript keeps its 2026-10-02 authored date; no PyPI upload or
version-specific archival DOI is claimed.

![GNN 4.0.0 overview of model notation, numerical execution and the 25-step workflow](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/download/v4.0.0/GNN-4.0.0-release-overview.png)
