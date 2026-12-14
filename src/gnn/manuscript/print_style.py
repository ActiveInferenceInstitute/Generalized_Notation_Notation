"""Apply GNN publication colours to the template's Web and Beamer derivatives.

The combined article already loads the complete manuscript preamble. The
template sends Beamer only the math subset and supplies its own HTML styles.
Prepare those two formats *before* Stage 04 validates and records their bytes.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_STYLE = re.compile(r"(<style(?:\s[^>]*)?>)(.*?)(</style>)", re.S | re.I)
_HEX = re.compile(r"#[\da-fA-F]{6}\b")
_COLORS = {
    "#0f1420": "#101010",
    "#161c2b": "#181818",
    "#e6eaf2": "#eeeeee",
    "#2a3447": "#343434",
    "#2c3e50": "#222222",
    "#bdc3c7": "#cccccc",
    "#ecf0f1": "#efefef",
    "#7e8ce8": "#ff9999",
    "#5b6ee0": "#a71313",
    "#1f6f8b": "#911111",
    "#3498db": "#ab1515",
}
_SLIDE_STYLE = r"""% GNN print palette
\definecolor{GNNInk}{HTML}{131313}
\definecolor{GNNAccent}{HTML}{A71313}
\setbeamercolor{structure}{fg=GNNInk}
\setbeamercolor{frametitle}{fg=GNNInk}
\setbeamercolor{alerted text}{fg=GNNAccent}
\setbeamercolor{bibliography entry author}{fg=GNNInk}
\setbeamercolor{bibliography entry location}{fg=GNNInk}
\setbeamercolor{bibliography entry note}{fg=GNNInk}
"""


def _ink(match: re.Match[str]) -> str:
    color = match[0].lower()
    if color in _COLORS:
        return _COLORS[color]
    r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    if r >= g == b:
        return color
    level = round(0.299 * r + 0.587 * g + 0.114 * b)
    return "#" + f"{level:02x}" * 3


def web_source(html: str) -> str:
    """Map the renderer's embedded stylesheet colours, leaving anchors intact."""
    return _STYLE.sub(lambda m: m[1] + _HEX.sub(_ink, m[2]) + m[3], html)


def slide_source(tex: str) -> str:
    """Keep frame contents unchanged, including code examples."""
    pre, mark, body = tex.partition(r"\begin{document}")
    if not mark or "{beamer}" not in pre:
        raise ValueError("Expected a generated Beamer document")
    if _SLIDE_STYLE in pre:
        return tex
    pre = re.sub(r"\\textcolor\[rgb\]\{[0-9., ]+\}", r"\\textcolor{GNNInk}", pre)
    return pre + _SLIDE_STYLE + mark + body


def prepare_derivatives(root: Path) -> list[Path]:
    """Style only the declared sections in the disposable render checkout."""
    output = root / "output"
    sections = sorted((root / "docs/manuscript").glob("[0-9][0-9]_*.md"))
    sections.extend(sorted((root / "docs/manuscript").glob("S[0-9][0-9]_*.md")))
    paths = [output / "web/index.html"]
    paths.extend(output / "web" / f"manuscript__{s.stem}.html" for s in sections)
    paths.extend(output / "slides" / f"{s.stem}_slides.tex" for s in sections)
    changed = []
    for path in paths:
        if not path.is_file():
            continue
        if path.resolve() != path.absolute() or not re.fullmatch(
            r"[A-Za-z0-9_]+\.(tex|html)", path.name
        ):
            raise ValueError(f"Unexpected derivative path {path}")
        raw = path.read_text(encoding="utf-8")
        updated = slide_source(raw) if path.suffix == ".tex" else web_source(raw)
        if raw == updated:
            continue
        path.write_text(updated, encoding="utf-8")
        if path.suffix == ".tex":
            # The existing deck AUX supplies references from Stage 03.
            # Use the admitted compiler in the same directory as the template.
            try:
                subprocess.run(
                    [
                        "xelatex",
                        "-no-shell-escape",
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        path.name,
                    ],
                    cwd=path.parent,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    timeout=180,
                )
            except (OSError, subprocess.SubprocessError):
                path.write_text(raw, encoding="utf-8")
                raise
        changed.append(path.relative_to(root))
    return changed
