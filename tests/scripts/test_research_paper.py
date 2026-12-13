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


IDENTITY = {
    "author": "Daniel Ari Friedman",
    "affiliation": "Active Inference Institute",
    "orcid": "0000-0001-6232-9096",
}


def set_byline(manuscript, **settings):
    path = manuscript / "config.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **settings}))


@pytest.mark.needs_pandoc
def test_named_coauthors_preserve_order(manuscript):
    set_byline(manuscript, author=["A. Garcia", "B. Chen"])
    result = cli(manuscript, "check")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["authors"] == [
        {"name": "A. Garcia"},
        {"name": "B. Chen"},
    ]


@pytest.mark.parametrize(
    "settings",
    [
        {"author": IDENTITY["affiliation"]},
        {"affiliation": "Institute"},
        {"author": ["A", "B"], "orcid": IDENTITY["orcid"]},
        {**IDENTITY, "orcid": "0000-0001-6232-9097"},
        {**IDENTITY, "affiliation": " "},
        {**IDENTITY, "author": "A. Garcia\nB. Chen"},
    ],
)
def test_reject_ambiguous_byline(manuscript, settings):
    set_byline(manuscript, **settings)
    result = cli(manuscript, "check")
    assert result.returncode == 1 and "byline" in result.stderr


def verify_byline(out, html, pdf):
    author, institute, orcid = IDENTITY.values()
    assert f'<meta name="author" content="{author}"' in html
    assert f'<meta name="citation_author_institution" content="{institute}"' in html
    assert f'<meta name="citation_author" content="{institute}"' not in html
    assert f"https://orcid.org/{orcid}" in html
    assert author in pdf and institute in pdf and orcid in pdf
    info = subprocess.check_output(["pdfinfo", out / "paper.pdf"], text=True)
    assert (
        next(
            line.split(":", 1)[1].strip()
            for line in info.splitlines()
            if line.startswith("Author:")
        )
        == author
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
    set_byline(manuscript, **IDENTITY)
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
    verify_byline(out, html, text)
    (manuscript / "references.bib").write_text("")
    assert cli(manuscript, "build", "--out", str(out)).returncode != 0
    assert (out / "manifest.json").read_bytes() == before


def add_pages(manuscript):
    sources = []
    for index in range(5):
        image = f"figures/plate-{index}.svg"
        (manuscript / image).write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="670">'
            f'<rect width="{100 + index * 100}" height="480" fill="teal"/></svg>'
        )
        sources.append({"image": image, "alt": f"Width of bar {index}."})
        if index:
            sources[-1]["heading"] = f"Observation {index}"
    return sources


def configure(manuscript, pages):
    config = manuscript / "config.yaml"
    settings = yaml.safe_load(config.read_text())
    settings["front_matter"] = pages
    config.write_text(yaml.safe_dump(settings))


@pytest.mark.needs_pandoc
def test_illustrated_sources_bind_order_and_content(manuscript):
    pages = add_pages(manuscript)
    configure(manuscript, pages)
    result = cli(manuscript, "check")
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    assert record["front_matter"] == pages
    for page in pages:
        assert (
            record["inputs"]["docs/manuscript/" + page["image"]]
            == hashlib.sha256((manuscript / page["image"]).read_bytes()).hexdigest()
        )


@pytest.mark.needs_pandoc
@pytest.mark.parametrize(
    "case", ["count", "heading", "alt", "duplicate", "external", "raw", "copy"]
)
def test_reject_bad_pages(manuscript, case):
    pages = add_pages(manuscript)
    if case == "count":
        pages.pop()
    elif case == "heading":
        del pages[2]["heading"]
    elif case == "alt":
        pages[0]["alt"] = " "
    elif case == "duplicate":
        pages[3]["image"] = pages[1]["image"]
    elif case == "external":
        pages[3]["image"] = "https://example.org/x.svg"
    elif case == "raw":
        pages[1]["alt"] = "Two bins.\n\n# New heading"
    else:
        (manuscript / pages[1]["image"]).write_bytes(
            (manuscript / pages[0]["image"]).read_bytes()
        )
    configure(manuscript, pages)
    result = cli(manuscript, "check")
    assert result.returncode == 1, result.stderr


@pytest.mark.needs_pandoc
@pytest.mark.needs_paper_template
def test_template_pdf_and_html_order(manuscript, tmp_path):
    pages = add_pages(manuscript)
    configure(manuscript, pages)
    set_byline(manuscript, **IDENTITY)
    out = tmp_path / "illustrated"
    result = cli(manuscript, "build", "--out", str(out))
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    pdf = subprocess.check_output(["pdftotext", out / "paper.pdf", "-"], text=True)
    leaves = pdf.split("\f")
    assert len(leaves) - 1 == record["template"]["pages"]
    assert "Counting two bins" in leaves[0]
    html = (out / "index.html").read_text()
    verify_byline(out, html, leaves[0])
    for index, page in enumerate(pages[1:], 1):
        assert page["heading"] in leaves[index]
        assert page["alt"] in leaves[index]
        assert html.index(pages[index - 1]["alt"]) < html.index(page["alt"])
    assert "We counted 2 bins" in "".join(leaves[5:])
