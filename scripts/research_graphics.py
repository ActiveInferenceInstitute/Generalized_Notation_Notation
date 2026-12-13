"""Small deterministic SVG vocabulary for companion papers. No plotting runtime."""

from html import escape
from pathlib import Path

INK = "#10283D"
MUTED = "#41576B"
PAPER = "#F1F5F5"
WHITE = "#FFFFFF"
RULE = "#BACCD3"
TEAL = "#087564"
GOLD = "#FFBC62"
MINT = "#61E1CA"
BLUE = "#3962BA"
RUST = "#A3411D"


class Plate:
    """A 1000 by 1060 illustration with an explicit reading order."""

    def __init__(self, series, title, number, *, accent=TEAL, light=MINT):
        self.parts = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="1060" '
            'viewBox="0 0 1000 1060" role="img" aria-labelledby="title">',
            f'<title id="title">{escape(series)} · {escape(title)}</title>',
        ]
        self.light, self.accent = light, accent
        self.rect(0, 0, 1000, 1060, PAPER if number else INK)
        self.rect(0, 0, 1000, 164, INK)
        self.text(50, 55, series.upper(), 23, light, bold=True)
        self.text(
            950, 55, f"{number:02} / 04" if number else "GNN", 23, WHITE, end=True
        )
        self.text(48, 125, title, 46, WHITE, bold=True)

    def text(
        self, x, y, value, size=29, color=INK, *, bold=False, end=False, center=False
    ):
        anchor = "end" if end else "middle" if center else "start"
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" font-family="DejaVu Sans, sans-serif" '
            f'font-size="{size}" font-weight="{700 if bold else 400}" '
            f'text-anchor="{anchor}" fill="{color}">{escape(str(value))}</text>'
        )

    def rect(self, x, y, w, h, color, radius=0):
        if w < 0 or h < 0:
            raise ValueError("Negative rectangle extent")
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" '
            f'rx="{radius:g}" fill="{color}"/>'
        )

    def dot(self, x, y, r, color):
        self.parts.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" fill="{color}"/>')

    def line(self, x1, y1, x2, y2, color=RULE, width=2):
        self.parts.append(
            f'<path d="M{x1:g} {y1:g} L{x2:g} {y2:g}" stroke="{color}" stroke-width="{width:g}"/>'
        )

    def curve(self, x1, y1, x2, y2, color, width=4):
        """Connect two horizontal positions with a smooth, monotone slope."""
        mid = (x1 + x2) / 2
        self.parts.append(
            f'<path d="M{x1:g} {y1:g} C{mid:g} {y1:g} {mid:g} {y2:g} {x2:g} {y2:g}" '
            f'fill="none" stroke="{color}" stroke-width="{width:g}"/>'
        )

    def pair(self, y, label, probability, *, left=None, right=None):
        """Two complementary masses on a shared zero-to-one scale."""
        p = float(probability)
        if not 0 <= p <= 1:
            raise ValueError("Expected a probability between zero and one")
        self.text(50, y, label, 28, bold=True)
        self.text(
            950,
            y,
            f"{left or f'{p:.3f}'}    /    {right or f'{1 - p:.3f}'}",
            29,
            end=True,
        )
        self.rect(50, y + 19, 900, 40, GOLD)
        self.rect(50, y + 19, 900 * p, 40, self.accent)

    def note(self, line1, line2):
        self.line(50, 907, 950, 907)
        self.text(50, 963, line1, 28, self.accent, bold=True)
        self.text(50, 1012, line2, 26, MUTED)

    def svg(self):
        return "\n".join([*self.parts, "</svg>", ""])


def publish(folder: Path, pages: dict[str, Plate], check: bool) -> None:
    """Regenerate or compare the expected cover and four distinct pages."""
    if len(pages) != 5 or next(iter(pages)) != "cover":
        raise ValueError("Expected cover first and four named illustrations")
    for name, page in pages.items():
        dest = folder / (name + ".svg")
        data = page.svg().encode("utf-8")
        if check:
            if not dest.is_file() or dest.read_bytes() != data:
                raise ValueError(f"Stale or absent illustration: {dest.name}")
        else:
            dest.write_bytes(data)
