"""Exercise the standalone manuscript contract using only a synthetic paper."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research_paper.py"


@pytest.fixture
def manuscript(tmp_path):
    paper = tmp_path / "docs" / "manuscript"
    (paper / "figures").mkdir(parents=True)
    (tmp_path / "counts.json").write_text('{"OBSERVATIONS": 2}')
    config = {
        "title": "Counting two bins",
        "variables": "counts.json",
        "evidence": ["counts.json"],
    }
    (paper / "config.yaml").write_text(yaml.safe_dump(config))
    (paper / "00_abstract.md").write_text(
        "# Abstract\n\nWe counted {{OBSERVATIONS}} bins."
    )
    (paper / "01_results.md").write_text(
        "# Results\n\nBoth bins have mass $1/2$ [@bins].\n\n"
        "![Two bins of equal height.](figures/bins.svg)\n\n"
        "`[@sample-code-only]`\n"
    )
    (paper / "references.bib").write_text(
        "@book{bins, title={Counting}, author={Observer, A.}, year={2000}, publisher={Example}}"
    )
    (paper / "figures" / "bins.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="80" height="40">'
        '<path fill="navy" d="M10 10h20v30H10z M50 10h20v30H50z"/></svg>'
    )
    return paper


def cli(paper, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args, "--repo", str(paper.parents[1])],
        text=True,
        capture_output=True,
    )


@pytest.mark.needs_pandoc
def test_check_records_sources_and_hydrates_variables(manuscript):
    result = cli(manuscript, "check")
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    assert record["citations"] == ["bins"]
    assert (
        record["inputs"]["counts.json"]
        == hashlib.sha256(
            (manuscript.parents[1] / "counts.json").read_bytes()
        ).hexdigest()
    )
    assert "docs/manuscript/figures/bins.svg" in record["inputs"]


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        ("{{OBSERVATIONS}}", "{{MISSING}}", "No manuscript variable"),
        pytest.param(
            "[@bins]",
            "[@missing]",
            "Unresolved citations",
            marks=pytest.mark.needs_pandoc,
        ),
        pytest.param(
            "figures/bins.svg",
            "figures/absent.svg",
            "Missing file",
            marks=pytest.mark.needs_pandoc,
        ),
        pytest.param(
            "figures/bins.svg",
            "https://example.invalid/plot.png",
            "local file",
            marks=pytest.mark.needs_pandoc,
        ),
        pytest.param(
            "figures/bins.svg",
            "../../counts.json",
            "outside",
            marks=pytest.mark.needs_pandoc,
        ),
    ],
)
def test_invalid_source_fails_before_render(manuscript, original, replacement, message):
    for section in manuscript.glob("*.md"):
        section.write_text(section.read_text().replace(original, replacement))
    result = cli(manuscript, "check")
    assert result.returncode == 1
    assert message in result.stderr


@pytest.mark.needs_pandoc
def test_svg_must_include_its_own_image_resources(manuscript):
    (manuscript / "figures" / "bins.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><image href="missing.png"/></svg>'
    )
    assert "SVG resource must be embedded" in cli(manuscript, "check").stderr


def test_duplicate_section_number_fails(manuscript):
    (manuscript / "01_discussion.md").write_text("# Discussion")
    assert "prefixes must be unique" in cli(manuscript, "check").stderr


@pytest.mark.needs_manuscript_pdf
def test_build_offline_formats_and_leave_previous_build_on_failure(
    manuscript, tmp_path
):
    out = tmp_path / "output"
    result = cli(manuscript, "build", "--out", str(out))
    assert result.returncode == 0, result.stderr
    before = (out / "manifest.json").read_bytes()
    record = json.loads(before)
    for name, sha256 in record["outputs"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha256
    html = (out / "index.html").read_text()
    assert (
        "<math" in html
        and ("<svg" in html or "data:image/svg+xml" in html)
        and 'id="ref-bins"' in html
    )
    text = subprocess.check_output(["pdftotext", out / "paper.pdf", "-"], text=True)
    assert "We counted 2 bins" in text
    assert "Counting" in text
    (manuscript / "references.bib").write_text("")
    assert cli(manuscript, "build", "--out", str(out)).returncode != 0
    assert (out / "manifest.json").read_bytes() == before
