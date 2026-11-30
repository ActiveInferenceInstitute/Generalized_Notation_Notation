"""Keep `.zenodo.json` consistent with `CITATION.cff`.

Zenodo's GitHub integration reads `.zenodo.json` in place of `CITATION.cff`.
Its citation schema accepts one license string, so the two-license list in
`CITATION.cff` made the integration reject the v5.4.0 release. The legacy
`.zenodo.json` format also takes one license; these checks keep the shared
fields identical and the per-path licensing stated in the notes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load() -> tuple[dict[str, Any], dict[str, Any]]:
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    zenodo = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    return citation, zenodo


def test_zenodo_metadata_mirrors_citation() -> None:
    citation, zenodo = _load()
    assert zenodo["title"] == citation["title"]
    assert zenodo["description"] == citation["abstract"].strip()
    assert zenodo["keywords"] == citation["keywords"]
    assert zenodo["upload_type"] == "software"
    expected = [
        {
            "name": f"{author['family-names']}, {author['given-names']}",
            "affiliation": author["affiliation"],
            "orcid": author["orcid"].rsplit("/", 1)[-1],
        }
        for author in citation["authors"]
    ]
    assert zenodo["creators"] == expected


def test_zenodo_license_is_one_declared_spdx_id() -> None:
    citation, zenodo = _load()
    declared = citation["license"]
    declared = declared if isinstance(declared, list) else [declared]
    assert isinstance(zenodo["license"], str)
    assert zenodo["license"] == declared[0] == "Apache-2.0"
    notes = zenodo["notes"]
    for phrase in (
        "Apache License 2.0",
        "Creative Commons Attribution 4.0",
        "REUSE.toml",
    ):
        assert phrase in notes
    assert "CC BY-NC-SA 4.0" in notes and "5.3.0" in notes
