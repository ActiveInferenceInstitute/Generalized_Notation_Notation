"""Every optional dependency group must be documented in docs/SETUP.md.

``docs/SETUP.md`` (Dependency groups table and one subsection per extra) owns
the extras enumerated in ``pyproject.toml`` and their exact pins. The checks had
fallen behind: ``lsp`` and ``torchlens`` were missing, three experimental extras
were missing from the table, and an exact ``cpomdp`` pin was stale. These checks
keep the one guide in step with the declared extras, and keep the root
``SETUP_GUIDE.md`` a pointer to it.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SETUP = REPO_ROOT / "docs" / "SETUP.md"
SETUP_GUIDE = REPO_ROOT / "SETUP_GUIDE.md"


def _extras() -> dict[str, list[str]]:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return project["project"]["optional-dependencies"]


def _dependency_groups_section() -> str:
    text = SETUP.read_text(encoding="utf-8")
    return text.split("## Dependency groups", 1)[1].split("\n## ", 1)[0]


def test_setup_table_lists_every_extra() -> None:
    section = _dependency_groups_section()
    rows = set(re.findall(r"^\| `([a-z0-9-]+)` \|", section, re.M))
    assert rows == set(_extras()), (
        f"docs/SETUP.md dependency table: missing {sorted(set(_extras()) - rows)}, "
        f"unknown {sorted(rows - set(_extras()))}"
    )


def test_setup_has_a_section_per_extra() -> None:
    section = _dependency_groups_section()
    headings = re.findall(r"^### `([a-z0-9-]+)`:", section, re.M)
    assert set(headings) == set(_extras()), (
        f"docs/SETUP.md: missing {sorted(set(_extras()) - set(headings))}, "
        f"unknown {sorted(set(headings) - set(_extras()))}"
    )
    assert len(headings) == len(set(headings)), "docs/SETUP.md repeats an extra heading"


def test_exact_pins_quoted_in_setup_match_pyproject() -> None:
    text = SETUP.read_text(encoding="utf-8")
    declared = {
        name.lower(): version
        for requirements in _extras().values()
        for requirement in requirements
        for name, version in re.findall(r"^([A-Za-z0-9_.-]+)==([^;,\s]+)", requirement)
    }
    for name, version in re.findall(r"`([A-Za-z0-9_.-]+)==([^`]+)`", text):
        if name.lower() in declared:
            assert version == declared[name.lower()], (
                f"docs/SETUP.md quotes {name}=={version}; pyproject pins "
                f"{declared[name.lower()]}"
            )


def test_setup_guide_points_at_the_setup_page() -> None:
    text = SETUP_GUIDE.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 20, "SETUP_GUIDE.md must stay a short pointer"
    assert re.search(r"\]\(docs/SETUP\.md(?:#[a-z0-9-]+)?\)", text), (
        "SETUP_GUIDE.md must link to docs/SETUP.md"
    )
    assert "| `dev` |" not in text, "SETUP_GUIDE.md must not keep the extras table"
