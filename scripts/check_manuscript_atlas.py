"""Check the five front-matter images in the published PDF with Poppler."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PLATES = (
    ("cover", "GeneralizedNotationNotation"),
    ("matrices", "What does a column mean?"),
    ("conditioning", "How does a reading change belief?"),
    ("landscape", "Is it position or sensor bias?"),
    ("information", "What can time reveal?"),
)


def _page_text(pdf: Path, page: int) -> str:
    text = subprocess.check_output(
        ["pdftotext", "-f", str(page), "-l", str(page), str(pdf), "-"], text=True
    )
    return " ".join(text.split())


def _same_pixels(reference: Path, extracted: Path) -> bool:
    """PDF extraction separates the alpha channel from the RGB raster."""
    with Image.open(reference) as source, Image.open(extracted) as recovered:
        return (
            source.size == recovered.size
            and source.convert("RGBA").getchannel("A").getextrema() == (255, 255)
            and source.convert("RGB").tobytes() == recovered.convert("RGB").tobytes()
        )


def verify(root: Path = ROOT) -> None:
    pdf = root / "output/pdf/GeneralizedNotationNotation_combined.pdf"
    figures = root / "output/figures"
    registry = json.loads(
        (figures / "figure_registry.json").read_text(encoding="utf-8")
    )
    records = {row["label"]: row for row in registry["figures"]}
    for page, (key, title) in enumerate(PLATES, 1):
        if title not in _page_text(pdf, page):
            raise ValueError(f"Missing atlas heading on page {page}: {title}")
        entry = records["fig:atlas_" + key]
        expected = figures / f"gnn_atlas_{key}.png"
        if (
            entry["filename"] != expected.name
            or hashlib.sha256(expected.read_bytes()).hexdigest() != entry["png_sha256"]
        ):
            raise ValueError(f"Stale registry entry for {key}")
        with TemporaryDirectory() as directory:
            dest = Path(directory)
            subprocess.run(
                [
                    "pdfimages",
                    "-png",
                    "-f",
                    str(page),
                    "-l",
                    str(page),
                    str(pdf),
                    str(dest / "plate"),
                ],
                check=True,
            )
            images = []
            for path in dest.glob("*.png"):
                with Image.open(path) as extracted:
                    if extracted.mode == "L":
                        if extracted.getextrema() != (255, 255):
                            raise ValueError(f"Unexpected opacity mask on page {page}")
                    else:
                        images.append(path)
            if len(images) != 1 or not _same_pixels(expected, images[0]):
                raise ValueError(f"Embedded pixels differ on page {page} ({key})")
        with Image.open(expected) as plate:
            red, green, blue = plate.convert("RGB").split()
            if green.tobytes() != blue.tobytes() or any(
                r < g for r, g in zip(red.tobytes(), green.tobytes(), strict=True)
            ):
                raise ValueError(f"Expected only grayscale and red on page {page}")
        print(f"Page {page} matches {entry['filename']} and its registry digest")
    if "Contents" not in _page_text(pdf, 6) or "Abstract" not in _page_text(pdf, 7):
        raise ValueError(
            "Expected contents on page 6 and the manuscript abstract on page 7"
        )
    print("Contents and text abstract follow the graphical abstracts")


if __name__ == "__main__":
    verify()
