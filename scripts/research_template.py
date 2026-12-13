"""Isolated docxology/template worker for the standalone paper builder."""

import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import yaml


def main(work: Path) -> None:
    import infrastructure
    from infrastructure.rendering import RenderingConfig, RenderManager
    from PIL import Image
    from pypdf import PdfReader

    if Path(infrastructure.__file__).resolve().parent != Path.cwd() / "infrastructure":
        raise ValueError("Unexpected template renderer import")
    source, output = work / "manuscript", work / "output"
    assets = output / "figures"
    settings = yaml.safe_load((source / "config.yaml").read_text())
    config = replace(
        RenderingConfig.from_project_config(settings),
        manuscript_dir=str(source),
        output_dir=str(output),
        figures_dir=str(assets),
        pdf_dir=str(output / "pdf"),
    )
    manager = RenderManager(config, manuscript_dir=source, figures_dir=assets)
    inputs = [source / name for name in settings["paper"]["frontmatter"] + ["body.md"]]
    pdf = manager.render_combined_pdf(inputs, source, project_name="gnn")
    log = (pdf.parent / "_combined_manuscript.log").read_text(errors="replace")
    if re.search(
        r"Warning: (?:(?:Reference|Citation) .* undefined|There were undefined)|Missing character:",
        log,
    ):
        raise ValueError("Unresolved reference or missing glyph in final LaTeX pass")
    reader = PdfReader(pdf, strict=True)
    if len(reader.pages) < 7 or any(len(page.images) != 1 for page in reader.pages[:5]):
        raise ValueError("Expected five illustrated pages before the contents and body")
    stems = ["cover", "abstract-1", "abstract-2", "abstract-3", "abstract-4"]
    for leaf, stem in zip(reader.pages[:5], stems, strict=True):
        with Image.open(next(assets.glob(stem + ".*"))) as original:
            embedded = leaf.images[0].image
            if (
                embedded.size != original.size
                or embedded.convert("RGB").tobytes()
                != original.convert("RGB").tobytes()
            ):
                raise ValueError(f"Incorrect artwork on page for {stem}")
    (work / "paper.pdf").write_bytes(pdf.read_bytes())
    (work / "render.json").write_text(json.dumps({"pages": len(reader.pages)}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
