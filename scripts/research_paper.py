#!/usr/bin/env python3
"""Check or render a standalone, evidence-backed Markdown research paper on Linux."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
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
    author = config.get("author", [])
    if isinstance(author, str):
        author = [author]
    if not isinstance(author, list) or any(
        not isinstance(a, str) or not a.strip() for a in author
    ):
        raise PaperError("author must be a name or list of names")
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
    entries = json.loads(
        run("pandoc", "--from", "biblatex", "--to", "csljson", bibliography)
    )
    known = {entry["id"] for entry in entries}
    cited = set()
    figures = {}
    for node in nodes(document["blocks"]):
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
    record = {
        "format": "standalone-research-paper-v1",
        "title": config["title"],
        "sections": [p.name for p in sections],
        "citations": sorted(cited),
        "figures": sorted(figures),
        "evidence": sorted(evidence),
        "inputs": {p.relative_to(repo).as_posix(): digest(p) for p in sorted(inputs)},
        "builder_sha256": digest(Path(__file__)),
        "pandoc": run("pandoc", "--version").splitlines()[0],
    }
    return manuscript, bibliography, document, figures, author, record


def render(repo: Path, out: Path) -> dict:
    import fcntl

    manuscript, bibliography, document, figures, author, record = load_paper(repo)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".paper-") as tmp:
        stage = Path(tmp)
        metadata = stage / "metadata.yaml"
        metadata.write_text(
            yaml.safe_dump(
                {
                    "title": record["title"],
                    "author": author,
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
        run(
            *args,
            "--to=html5",
            "--mathml",
            "--embed-resources",
            "--output",
            stage / "index.html",
            source=json.dumps(document),
            cwd=manuscript,
        )

        # Give the two writers the same figure, in a format each natively supports.
        pdf_figures = {}
        for index, (target, path) in enumerate(figures.items()):
            if path.suffix.lower() == ".svg":
                pdf = stage / f"figure-{index}.pdf"
                run("inkscape", path, "--export-type=pdf", f"--export-filename={pdf}")
                pdf_figures[target] = str(pdf)
        if pdf_figures:
            record["svg_converter"] = run("inkscape", "--version").strip()
        for node in nodes(document["blocks"]):
            if node["t"] == "Image":
                link = node["c"][2]
                link[0] = pdf_figures.get(link[0], str(figures[link[0]]))
        run(
            *args,
            "--pdf-engine=xelatex",
            "-V",
            "geometry:margin=22mm",
            "-V",
            "mainfont:DejaVu Serif",
            "-V",
            "monofont:DejaVu Sans Mono",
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
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"research paper: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
