"""The type checker rejects parameter values that contradict their declaration.

Values are read with the shared matrix-literal reader against their
``StateSpaceBlock`` declaration, so a declared vector written ``{(a, b)}`` and
a declared 1xN matrix written the same way both agree; a value with the wrong
number of entries or axes is a ``[GNN-E002]`` error in every mode.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn.type_checker import GNNTypeChecker
from gnn.type_checker.checking import parameter_shape_errors

REPO = Path(__file__).resolve().parents[2]

MODEL = """## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Declared Shapes

## StateSpaceBlock
A[2,2,type=float]
C[2,type=float]
D[{d_dims},type=float]
W[1,2,type=float]
s[2,1,type=float]
o[2,1,type=int]

## Connections
D>s
s-A
A-o

## InitialParameterization
A={{(0.9, 0.1), (0.1, 0.9)}}
C={{(0.0, 1.0)}}
D={d_value}
W={{(0.25, 0.75)}}

## Time
Static

## Footer
Declared Shapes
"""


@pytest.mark.parametrize(
    ("d_dims", "d_value"),
    [
        ("2", "{(0.5, 0.5)}"),
        ("2,1", "{(0.5, 0.5)}"),
        ("2", "{0.5, 0.5}"),
        ("2", "{(0.5, 0.5),}"),
    ],
)
def test_values_matching_their_declaration_pass(d_dims: str, d_value: str) -> None:
    content = MODEL.format(d_dims=d_dims, d_value=d_value)
    assert parameter_shape_errors(content) == []
    result = GNNTypeChecker().validate_content(content)
    assert result["valid"] is True, result["errors"]


#: The 1xN matrix W declared as 1x3 but given two entries.
CONTRADICTION = MODEL.format(d_dims="2", d_value="{(0.5, 0.5)}").replace(
    "W[1,2,type=float]", "W[1,3,type=float]"
)


@pytest.mark.parametrize("strict", [False, True])
def test_contradicting_value_is_an_error_in_every_mode(strict: bool) -> None:
    line = CONTRADICTION.splitlines().index("W={(0.25, 0.75)}") + 1
    result = GNNTypeChecker(strict_mode=strict).validate_content(CONTRADICTION)
    assert result["valid"] is False
    assert result["errors"] == [
        "[GNN-E002] Matrix 'W': declared shape 1x3 but parameterization has "
        f"shape 2 (line {line})"
    ]


def test_strict_directory_run_fails_on_a_shape_contradiction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "gnn.type_checker.visualizer.generate_all_visualizations",
        lambda *_args, **_kwargs: [],
    )
    source = tmp_path / "models"
    source.mkdir()
    (source / "wrong.md").write_text(CONTRADICTION, encoding="utf-8")
    assert GNNTypeChecker().validate_gnn_files(source, tmp_path / "loose") == 2
    strict = GNNTypeChecker().validate_gnn_files(
        source, tmp_path / "strict", strict=True
    )
    assert strict is False


def _runnable_models() -> list[Path]:
    return sorted(
        path
        for path in (REPO / "input" / "gnn_files").rglob("*.md")
        if "## InitialParameterization" in path.read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    "path", _runnable_models(), ids=lambda path: path.relative_to(REPO).as_posix()
)
def test_runnable_models_agree_with_their_declarations(path: Path) -> None:
    assert parameter_shape_errors(path.read_text(encoding="utf-8")) == []
