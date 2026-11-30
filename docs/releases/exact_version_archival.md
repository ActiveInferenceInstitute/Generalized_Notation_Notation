# Exact released-version archival

The project concept DOI is [10.5281/zenodo.7803313](https://doi.org/10.5281/zenodo.7803313).
It identifies the version family and resolves to the latest published record.
A specific software release needs its own version DOI and directly verified
public archive. The [2023 article record 7803328](https://zenodo.org/records/7803328)
is a historical manuscript publication, not a GNN 4.x software version.

## Published GNN 5.4.0 record

The current software source record is
[10.5281/zenodo.24701025](https://doi.org/10.5281/zenodo.24701025), version
`v5.4.0`, a new version of the project concept. Its rights list Apache-2.0 and
CC BY 4.0, and a note states the per-path licensing and the 5.3.0 boundary. The
record supplements the
[`v5.4.0` tree](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/v5.4.0)
at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436`.

Zenodo's GitHub integration rejected the release: its citation schema accepts
one license string, and `CITATION.cff` lists two. The record owner deposited the
GitHub source ZIP of the tag through the Zenodo API on 2026-11-30.

Directly downloading the public file established:

- Provider MD5: `280a511cbd460435bb186a913357acd0`; downloaded bytes match.
- ZIP SHA-256: `00b6baffcb550b2b6506d29bbdd17e9a6c49a764c9b04e51cec7bb9618a46de5`.
- Source parity: all 3,828 tracked Git blobs match the tag, with no missing,
  extra or different files.
- The archived `output/pdf/GeneralizedNotationNotation_combined.pdf` is
  byte-identical to the release's `GNN-v5.4.0-manuscript.pdf`
  (`a1c0022eee0f0f6f9f3bebbe95a32b1d8d81a563d0ce5aa01eb73a95a077b7c7`, as listed in
  its `SHA256SUMS`).

The [archive verification receipt](../development/zenodo_5_4_0_source_archive.json)
records these results. As with the earlier integration records, the source ZIP
does not include the wheel, sdist or `SHA256SUMS`, which are served from
release-assets commit `e0ea668cb11c2d941675c24f2c91a91368258901`.

## Archiving later releases

[`.zenodo.json`](../../.zenodo.json) supplies the integration's metadata, so
publishing a GitHub release archives it again. Its legacy format takes one
license: it names Apache-2.0, and its notes state the CC BY 4.0 documentation
license. After the integration publishes a version, the record owner adds
`cc-by-4.0` to the record's rights, then downloads the public file and records
its checksum and source parity in a receipt like the one above.
`tests/docs/test_zenodo_metadata.py` keeps `.zenodo.json` consistent with
`CITATION.cff`.

## Published GNN 5.0.1 checkpoint

The published 5.0.1 software source record is
[10.5281/zenodo.23631909](https://doi.org/10.5281/zenodo.23631909), version
`v5.0.1`, paired with the immutable
[GitHub release](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v5.0.1).
Its released source is `e54813b4197df36f7ae0054d5e79f3ad2d5db0ff`, tree
`c81cb1848585e86c0feda51ec230f7abd3544dd5`, annotated tag object
`35e71d1a6f109f6e0d08fda2acd5a94376482cf4`.
Later development commits do not change that source or its acceptance.
The distinct published [FEP_Formal 2.1.0 manuscript](https://doi.org/10.5281/zenodo.23607007)
and [software source archive](https://doi.org/10.5281/zenodo.23631895)
retain their own DOI identities. Current archival success does not complete
the historical distribution-inventory requirement below.

## Verified GNN 4.0.1 source archive

The existing GitHub/Zenodo integration published
[record 23222085](https://zenodo.org/records/23222085), version `v4.0.1`, on
2026-10-07. Its exact version DOI is
[10.5281/zenodo.23222085](https://doi.org/10.5281/zenodo.23222085).
The DOI resolves publicly with matching software version metadata and a
supplement relation to the `v4.0.1` GitHub tag.

Directly downloading the public source ZIP established:

- Provider MD5: `aa9637842095c2e5e7a9c8788baeb8cc`; downloaded bytes match.
- ZIP SHA-256: `c2e74f9a5dfe0edf3356922f71eb5517cad33232ecc5752cac7e38aea1b6c227`.
- Source parity: all 3,169 tracked Git blobs match the peeled release commit
  `17c72cf0f98d7d3bbf0159d1b1cce8c77c4e4daf`, with no missing or different blobs.
- Included citation metadata, dependency lock and committed manuscript PDF.
  The archived PDF is byte-identical to the directly downloaded GitHub release PDF.
- Manuscript SHA-256: `56934a5bf5cc8633ec9b18a51d7417520715343f3dd6c0185c2ceedbaca6d056`.

The [archive verification receipt](../development/zenodo_4_0_1_exact_source_archive.json)
records the public checksum, DOI resolution and source parity.

The GitHub integration source ZIP does **not** include the separately attached
GitHub release wheel, sdist or `SHA256SUMS`. Source archival is verified;
complete distribution-asset archival has additional acceptance requirements.
A 4.1.0 version DOI is established only by its actual provider record, exact
metadata and downloaded source/distribution/manuscript parity. Keep the
archive-verification receipt among the version's release assets; do not assign
a DOI from expectation or reuse a historical DOI as the current software DOI.

## GNN 4.1.0 archival acceptance

The published [record 23245091](https://zenodo.org/records/23245091), version
`v4.1.0`, has exact DOI
[10.5281/zenodo.23245091](https://doi.org/10.5281/zenodo.23245091).
Its existing provider source ZIP and manuscript parity were verified at the
historical source epoch recorded in [the backlog](../../TO-DO.md).
Preserve that ZIP, metadata and DOI when completing the separate inventory.

On 2026-10-26, the 13 public GitHub release assets plus exact tagged citation
and license files were staged and hash-verified as a 15-file supplement for
peeled release source `9255e19f951d4c9c1461514464d420bd3fc8b912`.
Staging is not provider archival acceptance. Upload requires the record owner's
actual editing controls; a signed-in account without them cannot complete it.
Do not create a duplicate version/concept to work around that prerequisite.
After an authorized edit, independently download every public file and verify
its size/hash inventory and the unchanged original source ZIP before closing E5.

For the full archival scope, the provider package also needs the accepted
wheel, sdist, manuscript, `SHA256SUMS` and citation metadata. Preserve the original
filenames and compute SHA-256 from every upload and direct public download.
Metadata must name version `4.1.0`, the exact repository/tag, the existing
credited creators and declared license; preserve the concept/version DOI
relationship. Do not reuse a historical DOI as a current software DOI.

Prepare a manifest containing release commit, annotated/peeled tag IDs, provider
record/version DOI, exact filename, size and SHA-256 for every artifact. The
software wheel must already pass installation outside the checkout and the
source distribution must match the accepted source. Verify public DOI resolution,
version metadata and artifact hashes only after provider publication succeeds.
Update canonical citation/release metadata together, while retaining historical
version DOI references in prior release records.

Adding files or publishing a new provider record requires the archive owner's
connected, authorized provider access. Read-only public record access does not
grant upload authority. Stop for an actual provider authentication or account
ownership blocker; never modify credentials, permissions, legal settings or
payments. A PyPI upload remains a separate publication with an identified
package destination and owner.
