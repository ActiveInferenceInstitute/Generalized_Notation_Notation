"""Write a standalone teaching figure. The model and testing table come from check.py."""

import argparse
import json
from fractions import Fraction as Q
from pathlib import Path

from check import independent, optimal, report


def series():
    data = report()
    rows = []
    for k, hist in enumerate(independent(*data["fresh"], 80)):
        power = optimal(hist)["power"]
        if str(k) in data["blocks"] and power != data["blocks"][str(k)]["power"]:
            raise ArithmeticError("Inconsistent power")
        rows.append(float(power))
    return {
        "power": rows,
        "four": [
            float(r["power"])
            for r in (
                data["four"]["held"],
                data["four"]["hidden"],
                data["four"]["marked"],
                data["blocks"]["4"],
            )
        ],
        "replay": [
            float(data["replayed64"][key]) for key in ("power", "false_positive")
        ],
        "target": float(Q(9, 10)),
    }


def render():
    template = Path(__file__).with_name("study.html").read_text(encoding="utf-8")
    if template.count("/*DATA*/null") != 1:
        raise ValueError("Missing data slot")
    return template.replace("/*DATA*/null", json.dumps(series(), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(), encoding="utf-8")
