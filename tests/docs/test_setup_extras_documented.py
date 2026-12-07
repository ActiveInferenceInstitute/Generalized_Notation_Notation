"""Every optional dependency group must be documented in both setup guides.

``docs/SETUP.md`` (Dependency groups table) and ``SETUP_GUIDE.md`` (Optional
Package Groups sections) each enumerate the extras in ``pyproject.toml``. Both
had fallen behind: ``lsp`` and ``torchlens`` were missing from both, three
experimental extras were missing from the table, and an exact ``cpomdp`` pin
was stale. These checks keep the guides in step with the declared extras and
their exact pins.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _extras() -> dict[str, list[str]]:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return project["project"]["optional-dependencies"]


def test_setup_table_lists_every_extra() -> None:
    text = (REPO_ROOT / "docs" / "SETUP.md").read_text(encoding="utf-8")
    section = text.split("## Dependency groups", 1)[1].split("\n## ", 1)[0]
    rows = set(re.findall(r"^\| `([a-z0-9-]+)` \|", section, re.M))
    assert rows == set(_extras()), (
        f"docs/SETUP.md dependency table: missing {sorted(set(_extras()) - rows)}, "
        f"unknown {sorted(rows - set(_extras()))}"
    )


def test_setup_guide_has_a_section_per_extra() -> None:
    text = (REPO_ROOT / "SETUP_GUIDE.md").read_text(encoding="utf-8")
    headings = re.findall(r"^### (\d+)\. \*\*([a-z0-9-]+)\*\*", text, re.M)
    names = [name for _, name in headings]
    assert set(names) == set(_extras()), (
        f"SETUP_GUIDE.md: missing {sorted(set(_extras()) - set(names))}, "
        f"unknown {sorted(set(names) - set(_extras()))}"
    )
    assert [int(n) for n, _ in headings] == list(range(1, len(headings) + 1))


def test_exact_pins_quoted_in_the_setup_guide_match_pyproject() -> None:
    text = (REPO_ROOT / "SETUP_GUIDE.md").read_text(encoding="utf-8")
    declared = {
        name.lower(): version
        for requirements in _extras().values()
        for requirement in requirements
        for name, version in re.findall(r"^([A-Za-z0-9_.-]+)==([^;,\s]+)", requirement)
    }
    for name, version in re.findall(r"`([A-Za-z0-9_.-]+)==([^`]+)`", text):
        if name.lower() in declared:
            assert version == declared[name.lower()], (
                f"SETUP_GUIDE.md quotes {name}=={version}; pyproject pins "
                f"{declared[name.lower()]}"
            )
