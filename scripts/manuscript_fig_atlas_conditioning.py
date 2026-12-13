"""Generate the conditioning plate from the manuscript's static perception model."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.lib.manuscript_atlas import render

    print(render("conditioning"))
