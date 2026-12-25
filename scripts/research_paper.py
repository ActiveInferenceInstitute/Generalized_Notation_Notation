#!/usr/bin/env python3
"""Check or render a standalone, evidence-backed Markdown research paper on Linux."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import yaml


class PaperError(ValueError):
    """A manuscript or renderer cannot satisfy the build contract."""


def run(*args: str | Path, source: str | None = None, cwd: Path | None = None) -> str:
    result = subprocess.run(args, input=source, cwd=cwd, capture_output=True, text=True)
    if result.returncode:
        raise PaperError(
            result.stderr.strip() or f"{args[0]} exited with {result.returncode}"
        )
    return result.stdout


def local_file(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise PaperError(f"Expected a relative file path under {root}: {name!r}")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise PaperError(f"Missing file or path outside {root}: {name}")
    return path


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def nodes(value):
    """Iterate through Pandoc nodes, including captions, tables and nested blocks."""
    if isinstance(value, dict):
        if "t" in value:
            yield value
        for item in value.values():
            yield from nodes(item)
    elif isinstance(value, list):
        for item in value:
            yield from nodes(item)


def check_svg(path: Path) -> None:
    """Embedded vector figures must carry all their drawing resources."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise PaperError(f"Invalid SVG {path.name}: {exc}") from exc
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag in {"script", "foreignObject"}:
            raise PaperError(f"Expected a static SVG figure: {path.name}")
        for name, value in element.attrib.items():
            if name.rsplit("}", 1)[-1] == "href" and tag != "a":
                if not value.startswith(("#", "data:image/png;", "data:image/jpeg;")):
                    raise PaperError(
                        f"SVG resource must be embedded in {path.name}: {value}"
                    )
        styles = [
            *element.attrib.values(),
            element.text or "" if tag == "style" else "",
        ]
        for style in styles:
            urls = re.findall(r"url\(\s*['\"]?([^)'\"]+)", style, re.IGNORECASE)
            if "@import" in style.lower() or any(
                not url.startswith("#") for url in urls
            ):
                raise PaperError(
                    f"SVG styles require a non-embedded resource: {path.name}"
                )


TEMPLATE_REVISION = "c8f4a979978f103d7ab4631b6fc8a38dee36a34f"
ADAPTER = Path(__file__).with_name("research_template.py")


def illustrated_pages(manuscript, pages, inputs):
    """Admit a cover and four independent, local, captioned graphics in order."""
    if not isinstance(pages, list) or len(pages) != 5:
        raise PaperError("front_matter requires one cover and four graphical abstracts")
    seen = set()
    for index, page in enumerate(pages):
        fields = {"image", "alt", "heading"} if index else {"image", "alt"}
        if not isinstance(page, dict) or set(page) != fields:
            raise PaperError(f"Expected {sorted(fields)} on page {index + 1}")
        for field, value in page.items():
            if (
                not isinstance(value, str)
                or not value.strip()
                or not value.isprintable()
            ):
                raise PaperError(f"Expected one nonempty line for {field}")
            if field != "image" and re.search(r"[\[\]\\$\x60{}<>]", value):
                raise PaperError(f"Use plain text for {field}")
        name = page["image"]
        if (
            not re.fullmatch(r"[a-zA-Z0-9_./-]+\.(?:png|jpe?g|svg)", name)
            or ".." in Path(name).parts
        ):
            raise PaperError(f"Expected a local graphic for page {index + 1}")
        image = local_file(manuscript, name)
        if image != manuscript / name:
            raise PaperError("A front matter image cannot be a symlink")
        if image.suffix == ".svg":
            check_svg(image)
        fingerprint = digest(image)
        if fingerprint in seen:
            raise PaperError("Each opening page must have a distinct graphic")
        seen.add(fingerprint)
        inputs.add(image)
    return pages


def byline(config):
    """Keep author names separate from institutional and identifier metadata."""
    names = config.get("author", [])
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, list):
        raise PaperError("The byline needs a name or list of names")

    def text(value):
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value.splitlines()) != 1
        ):
            raise PaperError("Each byline field must be a non-empty single line")
        return value.strip()

    people = [{"name": text(name)} for name in names]
    if any(
        " ".join(p["name"].casefold().split()) == "active inference institute"
        for p in people
    ):
        raise PaperError(
            "Active Inference Institute belongs in the byline as an affiliation"
        )
    for field in ("affiliation", "orcid"):
        if field in config:
            if len(people) != 1:
                raise PaperError(f"The byline needs exactly one author for {field}")
            people[0][field] = text(config[field])
    if "orcid" in config:
        identifier = people[0]["orcid"]
        if not re.fullmatch(r"[0-9]{4}(?:-[0-9]{4}){2}-[0-9]{3}[0-9X]", identifier):
            raise PaperError("Expected a hyphenated ORCID in the byline")
        # ISO 7064 MOD 11-2, with X representing a check digit of ten.
        total = 0
        for digit in identifier.replace("-", "")[:-1]:
            total = (total + int(digit)) * 2
        if identifier[-1] != "0123456789X"[(12 - total % 11) % 11]:
            raise PaperError("Invalid ORCID check digit in the byline")
    return people


def paper_doi(config):
    """Return the identifier reserved for this edition of the paper, if it has one."""
    if "doi" not in config:
        return ""
    doi = config["doi"]
    if not isinstance(doi, str) or not re.fullmatch(
        r"10\.[0-9]{4,9}/[A-Za-z0-9._;()/:-]+", doi
    ):
        raise PaperError(
            "The byline DOI needs the bare form 10.5281/zenodo.1234, without a URL"
        )
    return doi


def byline_details(people, doi=""):
    """Use literal Pandoc nodes so identifiers and affiliations stay out of author tags."""

    def linked(label, target):
        link = {
            "t": "Link",
            "c": [["", [], []], [{"t": "Str", "c": label}], [target, ""]],
        }
        return {"t": "Para", "c": [link]}

    blocks, tags = [], []
    for person in people:
        tags.append(
            f'<meta name="citation_author" content="{escape(person["name"])}" />'
        )
        if "affiliation" in person:
            institute = person["affiliation"]
            tags.append(
                f'<meta name="citation_author_institution" content="{escape(institute)}" />'
            )
            blocks.append({"t": "Para", "c": [{"t": "Str", "c": institute}]})
        if "orcid" in person:
            identifier = person["orcid"]
            target = f"https://orcid.org/{identifier}"
            tags.append(f'<meta name="citation_author_orcid" content="{target}" />')
            blocks.append(linked("ORCID " + identifier, target))
    if doi:
        tags.append(f'<meta name="citation_doi" content="{escape(doi)}" />')
        blocks.append(linked("DOI " + doi, f"https://doi.org/{doi}"))
    return blocks, "\n".join(tags)


def html_pages(pages):
    """Construct Pandoc blocks without parsing captions as author markup."""
    blocks = []
    for page in pages:
        if "heading" in page:
            blocks.append(
                {
                    "t": "Header",
                    "c": [1, ["", [], []], [{"t": "Str", "c": page["heading"]}]],
                }
            )
        alt = [{"t": "Str", "c": page["alt"]}]
        blocks.append(
            {
                "t": "Para",
                "c": [{"t": "Image", "c": [["", [], []], alt, [page["image"], ""]]}],
            }
        )
        blocks.append({"t": "Para", "c": alt})
    return blocks


def template_pdf(stage, document, manuscript, bibliography, figures, author, record):
    """Run the native combined PDF renderer against a confined, hydrated project."""
    if not os.environ.get("TEMPLATE_ROOT"):
        raise PaperError("Set TEMPLATE_ROOT to a locked docxology/template checkout")
    root = Path(os.environ["TEMPLATE_ROOT"]).resolve()
    interpreter = root / ".venv/bin/python"
    if not interpreter.is_file():
        raise PaperError("Run uv sync --locked in TEMPLATE_ROOT")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTHON"))}

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", root, *args], env=env, text=True
        ).strip()

    if git("rev-parse", "HEAD") != TEMPLATE_REVISION or git(
        "status", "--porcelain", "--", "infrastructure", "pyproject.toml", "uv.lock"
    ):
        raise PaperError(f"Expected clean docxology/template at {TEMPLATE_REVISION}")
    pages = record["front_matter"]
    with TemporaryDirectory(dir=root, prefix=".gnn-paper-") as tmp:
        work = Path(tmp)
        source, assets = work / "manuscript", work / "output/figures"
        source.mkdir()
        assets.mkdir(parents=True)

        def export(path, name):
            if path.suffix.lower() == ".svg":
                dest = assets / (name + ".png")
                run(
                    "rsvg-convert",
                    "--width",
                    "2000",
                    "--keep-aspect-ratio",
                    "--output",
                    dest,
                    path,
                )
                record["svg_converter"] = run("rsvg-convert", "--version").strip()
            else:
                dest = assets / (name + path.suffix.lower())
                dest.write_bytes(path.read_bytes())
            return "../figures/" + dest.name

        targets = {
            target: export(path, f"body-{i}")
            for i, (target, path) in enumerate(figures.items())
        }
        for node in nodes(document["blocks"]):
            if node["t"] == "Image":
                link = node["c"][2]
                link[0] = targets[link[0]]
        body = run(
            "pandoc",
            "-f",
            "json",
            "-t",
            "markdown-raw_tex-raw_html",
            "--wrap=none",
            source=json.dumps(document),
        )
        (source / "body.md").write_text(body, encoding="utf-8")
        (source / "references.bib").write_bytes(bibliography.read_bytes())
        plates = []
        cover = export(local_file(manuscript, pages[0]["image"]), "cover")
        for number, page in enumerate(pages[1:], 1):
            image = export(local_file(manuscript, page["image"]), f"abstract-{number}")
            plates.append(f"plate-{number}.md")
            (source / plates[-1]).write_text(
                f"# {page['heading']}\n\n![{page['alt']}]({image}){{#fig:abstract-{number}}}\n",
                encoding="utf-8",
            )
        settings = {
            "paper": {
                "title": record["title"],
                "frontmatter": plates,
                "cover": {
                    "image": "output/figures/" + Path(cover).name,
                    "alt": pages[0]["alt"],
                },
            },
            "authors": author,
            "metadata": {
                "geometry": "left=12mm,right=12mm,top=18mm,bottom=18mm"
                if record.get("equations")
                else "margin=0.8in",
                "fontsize": "11pt",
                "language": "en",
            },
            "rendering": {
                "section_breaks": False,
                "include_date": False,
                "cover_height_fraction": 0.63,
                "front_matter_figure_height_fraction": 0.72,
            },
        }
        if record.get("doi"):
            settings["publication"] = {"doi": record["doi"]}
        (source / "config.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
        if record.get("equations"):
            (work / "equations.json").write_text(json.dumps(record["equations"]))
        result = subprocess.run(
            [interpreter, "-B", "-I", ADAPTER, work],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
        if result.returncode:
            raise PaperError((result.stdout + result.stderr)[-3500:])
        (stage / "paper.pdf").write_bytes((work / "paper.pdf").read_bytes())
        record["template"] = {
            "revision": TEMPLATE_REVISION,
            "adapter_sha256": digest(ADAPTER),
            **json.loads((work / "render.json").read_text()),
        }


def equation_html(document: dict, config: dict) -> tuple[dict, list]:
    """Number one complete HTML tree. The PDF template consumes the original labels."""
    if "equations" not in config:
        return document, []
    if config["equations"] != "aii-publish/v1":
        raise PaperError("Expected equations: aii-publish/v1")
    if "front_matter" not in config:
        raise PaperError(
            "Numbered equations require the illustrated front_matter template"
        )
    tool = Path(os.environ.get("AII_PUBLISH", ""))
    if not tool.is_absolute() or not tool.is_file() or not os.access(tool, os.X_OK):
        raise PaperError(
            "Set AII_PUBLISH to the absolute path of the aii-publish executable"
        )
    with TemporaryDirectory(prefix="gnn-number-") as temp:
        root = Path(temp)
        source, target, index = (
            root / f"{x}.json" for x in ("source", "html", "labels")
        )
        source.write_text(json.dumps(document), encoding="utf-8")
        common = [tool, source, "--require-labels"]
        checked = json.loads(run(*common, "--check"))
        run(*common, "--target", "html", "--index", index, "-o", target)
        if checked != json.loads(index.read_bytes()):
            raise PaperError("Equation index changed after preflight")
        equations = checked["formalisms"]
        if not equations or any(
            row["kind"] != "equation"
            or not row["label"].startswith("eq:")
            or row["number"] != n
            for n, row in enumerate(equations, 1)
        ):
            raise PaperError(
                "Expected a sequence of equation displays with eq: identifiers"
            )
        return json.loads(target.read_bytes()), equations


def load_paper(repo: Path):
    manuscript = (repo / "docs" / "manuscript").resolve()
    if not manuscript.is_relative_to(repo):
        raise PaperError("The manuscript directory must belong to the repository")
    config_file = local_file(manuscript, "config.yaml")
    bibliography = local_file(manuscript, "references.bib")
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or not isinstance(config.get("title"), str)
        or not config["title"].strip()
    ):
        raise PaperError("config.yaml must supply a non-empty title")
    author = byline(config)
    doi = paper_doi(config)
    evidence = config.get("evidence", [])
    if not isinstance(evidence, list):
        raise PaperError("evidence must be a list of repository-relative files")
    inputs = {config_file, bibliography, *(local_file(repo, name) for name in evidence)}
    variables = {}
    if "variables" in config:
        variables_file = local_file(repo, config["variables"])
        inputs.add(variables_file)
        variables = json.loads(variables_file.read_text(encoding="utf-8"))
        if not isinstance(variables, dict) or any(
            not isinstance(value, (str, int, float, bool))
            or (isinstance(value, float) and not math.isfinite(value))
            for value in variables.values()
        ):
            raise PaperError("variables must be a JSON object of finite scalar values")

    sections = [
        local_file(manuscript, p.name)
        for p in sorted(manuscript.glob("[0-9][0-9]_*.md"))
    ]
    if not sections or sections[0].name != "00_abstract.md" or len(sections) < 2:
        raise PaperError(
            "Expected 00_abstract.md and at least one subsequent numbered section"
        )
    if len({p.name[:2] for p in sections}) != len(sections):
        raise PaperError("Section number prefixes must be unique")
    inputs.update(sections)
    source = "\n\n".join(p.read_text(encoding="utf-8") for p in sections)

    def substitute(match):
        key = match[1]
        if key not in variables:
            raise PaperError(f"No manuscript variable for {key}")
        return str(variables[key])

    source = re.sub(r"\{\{([A-Z][A-Z0-9_]*)\}\}", substitute, source)
    reader = "markdown-raw_html-raw_tex-yaml_metadata_block"
    document = json.loads(
        run("pandoc", "--from", reader, "--to", "json", source=source)
    )
    online, equations = equation_html(document, config)
    entries = json.loads(
        run("pandoc", "--from", "biblatex", "--to", "csljson", bibliography)
    )
    known = {entry["id"] for entry in entries}
    cited = set()
    figures = {}
    for node in nodes(online["blocks"]):
        if node["t"] == "Cite":
            cited.update(cite["citationId"] for cite in node["c"][0])
        elif node["t"] == "Image":
            _, alt, (target, _) = node["c"]
            url = urlsplit(target)
            if url.scheme or url.netloc or url.query or url.fragment or not alt:
                raise PaperError(
                    f"Figure needs a local file and a descriptive caption: {target}"
                )
            figure = local_file(manuscript, unquote(url.path))
            if figure.suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg"}:
                raise PaperError(f"Unsupported figure format: {target}")
            if figure.suffix.lower() == ".svg":
                check_svg(figure)
            inputs.add(figure)
            figures[target] = figure
    if not figures or not cited:
        raise PaperError("Expected at least one cited source and one captioned figure")
    if missing := sorted(cited - known):
        raise PaperError("Unresolved citations: " + ", ".join(missing))
    pages = (
        illustrated_pages(manuscript, config["front_matter"], inputs)
        if "front_matter" in config
        else []
    )
    record = {
        "format": "standalone-research-paper-v1",
        "title": config["title"],
        "authors": author,
        "sections": [p.name for p in sections],
        "citations": sorted(cited),
        "figures": sorted(figures),
        "evidence": sorted(evidence),
        "inputs": {p.relative_to(repo).as_posix(): digest(p) for p in sorted(inputs)},
        "builder_sha256": digest(Path(__file__)),
        "pandoc": run("pandoc", "--version").splitlines()[0],
    }
    if doi:
        record["doi"] = doi
    if pages:
        record["front_matter"] = pages
        record["format"] = "illustrated-research-paper-v1"
    if equations:
        record["equations"] = equations
    return manuscript, bibliography, document, online, figures, author, record


def font_options():
    """XeTeX on macOS can see TeX Live font files without system registration."""
    options = []
    for key, family, slant in [
        ("mainfont", "DejaVu Serif", "Italic"),
        ("monofont", "DejaVu Sans Mono", "Oblique"),
    ]:
        stem = family.replace(" ", "")
        if (
            sys.platform == "darwin"
            and shutil.which("kpsewhich")
            and all(
                subprocess.run(
                    ["kpsewhich", stem + suffix + ".ttf"], capture_output=True
                ).returncode
                == 0
                for suffix in ("", "-Bold", "-" + slant, "-Bold" + slant)
            )
        ):
            options.extend(
                [
                    "-V",
                    key + ":" + stem,
                    "-V",
                    key
                    + "options:Extension=.ttf,BoldFont=*-Bold,ItalicFont=*-"
                    + slant
                    + ",BoldItalicFont=*-Bold"
                    + slant,
                ]
            )
        else:
            options.extend(["-V", key + ":" + family])
    return options


def render(repo: Path, out: Path) -> dict:
    import fcntl

    manuscript, bibliography, document, online, figures, author, record = load_paper(
        repo
    )
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".paper-") as tmp:
        stage = Path(tmp)
        metadata = stage / "metadata.yaml"
        metadata.write_text(
            yaml.safe_dump(
                {
                    "title": record["title"],
                    "author": [person["name"] for person in author],
                    "lang": "en",
                    "reference-section-title": "References",
                    "link-citations": True,
                }
            ),
            encoding="utf-8",
        )
        args = [
            "pandoc",
            "--from=json",
            "--standalone",
            "--citeproc",
            "--fail-if-warnings",
            "--metadata-file",
            metadata,
            "--bibliography",
            bibliography,
        ]
        details, tags = byline_details(author, record.get("doi", ""))
        header = stage / "byline.html"
        if record.get("equations"):
            tags += """<style>
.aii-equation{display:flex;gap:1em;align-items:center;overflow:auto;padding:.4em 0}
.aii-equation math{margin:auto}
.equation-number{font-variant-numeric:tabular-nums;margin-left:auto}
.aii-equation:target{border-left:3px solid #941e17}
body{background:#fff;color:#151515} a,a:visited{color:#8d1814}
</style>"""
        header.write_text(tags, encoding="utf-8")
        html = {
            **online,
            "blocks": details
            + html_pages(record.get("front_matter", []))
            + online["blocks"],
        }
        run(
            *args,
            "--to=html5",
            "--include-in-header",
            header,
            "--mathml",
            "--embed-resources",
            "--output",
            stage / "index.html",
            source=json.dumps(html),
            cwd=manuscript,
        )

        if "front_matter" in record:
            template_pdf(
                stage, document, manuscript, bibliography, figures, author, record
            )
        else:
            document["blocks"] = details + document["blocks"]
            # Give the two writers the same figure, in a format each natively supports.
            converter = "inkscape" if shutil.which("inkscape") else "rsvg-convert"
            pdf_figures = {}
            for index, (target, path) in enumerate(figures.items()):
                if path.suffix.lower() == ".svg":
                    pdf = stage / f"figure-{index}.pdf"
                    if converter == "inkscape":
                        run(
                            converter,
                            path,
                            "--export-type=pdf",
                            f"--export-filename={pdf}",
                        )
                    else:
                        run(converter, "--format=pdf", "--output", pdf, path)
                    pdf_figures[target] = str(pdf)
            if pdf_figures:
                record["svg_converter"] = run(converter, "--version").strip()
            for node in nodes(document["blocks"]):
                if node["t"] == "Image":
                    link = node["c"][2]
                    link[0] = pdf_figures.get(link[0], str(figures[link[0]]))
            run(
                *args,
                "--pdf-engine=xelatex",
                "-V",
                "geometry:margin=22mm",
                *font_options(),
                "--output",
                stage / "paper.pdf",
                source=json.dumps(document),
                cwd=manuscript,
            )
        record["pdf_engine"] = run("xelatex", "--version").splitlines()[0]
        record["outputs"] = {
            name: digest(stage / name) for name in ("index.html", "paper.pdf")
        }
        (stage / "manifest.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        # Serialize simultaneous builds and publish the hash manifest last.
        directory = os.open(out, os.O_RDONLY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            for name in ("index.html", "paper.pdf", "manifest.json"):
                os.replace(stage / name, out / name)
        finally:
            os.close(directory)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("check", "build"):
        sub = commands.add_parser(command)
        sub.add_argument(
            "--repo", type=Path, default=Path.cwd(), help="manuscript repository"
        )
        if command == "build":
            sub.add_argument(
                "--out", required=True, type=Path, help="dedicated output directory"
            )
    args = parser.parse_args()
    try:
        repo = args.repo.resolve()
        record = (
            render(repo, args.out.resolve())
            if args.command == "build"
            else load_paper(repo)[-1]
        )
        print(json.dumps(record, indent=2))
    except (OSError, ValueError, yaml.YAMLError, subprocess.SubprocessError) as exc:
        print(f"research paper: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
