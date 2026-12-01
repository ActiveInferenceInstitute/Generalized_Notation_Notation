"""Serializing the same parsed model gives the same bytes in every format.

JSON, XML and YAML wrote the parser's wall-clock ``created_at`` /
``modified_at`` stamps, and PKL and Python wrote a ``Generated: <now>`` line,
so two serializations of one model differed. Timestamps a reader took from
the source document are model data and are still written; clock stamps need
``include_timestamps``, and ``SOURCE_DATE_EPOCH`` then replaces them.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gnn.parsers import GNNFormat, GNNParsingSystem, MarkdownGNNParser
from gnn.parsers.base_serializer import source_date_epoch
from gnn.parsers.common import GNNInternalRepresentation
from gnn.parsers.system import SERIALIZER_REGISTRY

SOURCE = Path(__file__).parents[2] / "input/gnn_files/discrete/simple_mdp.md"
FORMATS = sorted(SERIALIZER_REGISTRY, key=lambda fmt: fmt.value)
#: Formats that can carry model timestamps or a generation time.
STAMPED = (
    GNNFormat.JSON,
    GNNFormat.XML,
    GNNFormat.YAML,
    GNNFormat.PKL,
    GNNFormat.PYTHON,
    GNNFormat.PICKLE,
)


def _parse_later(hours: int) -> GNNInternalRepresentation:
    """Parse the source as if the parser ran ``hours`` later."""
    parsed = MarkdownGNNParser().parse_file(str(SOURCE))
    assert parsed.success, parsed.errors
    model = parsed.model
    assert not model.authored_timestamps
    model.created_at += timedelta(hours=hours)
    model.modified_at += timedelta(hours=hours)
    return model


@pytest.mark.parametrize("fmt", FORMATS, ids=lambda fmt: fmt.value)
def test_serializations_are_byte_identical(fmt: GNNFormat, tmp_path: Path) -> None:
    first, second = _parse_later(0), _parse_later(5)
    serializer = SERIALIZER_REGISTRY[fmt]()

    assert serializer.serialize(first) == serializer.serialize(second)
    assert serializer.serialize(first) == serializer.serialize(first)

    paths = [tmp_path / "first", tmp_path / "second"]
    for path, model in zip(paths, (first, second)):
        serializer.serialize_to_file(model, str(path))
    assert paths[0].read_bytes() == paths[1].read_bytes()


def test_authored_timestamps_are_kept_and_stable(tmp_path: Path) -> None:
    source = tmp_path / "authored.json"
    source.write_text(
        json.dumps(
            {
                "model_name": "Authored",
                "created_at": "2026-10-01T12:00:00+00:00",
                "modified_at": "2026-10-02T13:30:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    system = GNNParsingSystem()
    model = system.parse_file(source).model
    assert model.authored_timestamps == {"created_at", "modified_at"}

    for fmt in (GNNFormat.JSON, GNNFormat.YAML, GNNFormat.XML):
        text = system.serialize(model, fmt)
        assert "2026-10-01T12:00:00+00:00" in text
        assert "2026-10-02T13:30:00+00:00" in text
        assert system.serialize(model, fmt) == text

    reopened = system.parse_string(
        system.serialize(model, GNNFormat.JSON), GNNFormat.JSON
    )
    assert reopened.model.created_at == model.created_at
    assert reopened.model.modified_at == model.modified_at


@pytest.mark.parametrize("fmt", STAMPED, ids=lambda fmt: fmt.value)
def test_clock_timestamps_need_the_option(fmt: GNNFormat) -> None:
    model = _parse_later(0)
    default = SERIALIZER_REGISTRY[fmt]().serialize(model)
    stamped = SERIALIZER_REGISTRY[fmt](include_timestamps=True).serialize(model)
    assert default != stamped
    if fmt in (GNNFormat.PKL, GNNFormat.PYTHON):
        assert "Generated:" in stamped and "Generated:" not in default
    elif fmt is not GNNFormat.PICKLE:
        assert model.created_at.isoformat() in stamped
        assert "created_at" not in default


@pytest.mark.parametrize("fmt", STAMPED, ids=lambda fmt: fmt.value)
def test_source_date_epoch_replaces_clock_timestamps(
    fmt: GNNFormat, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1767225600")
    epoch = datetime(2026, 1, 1, tzinfo=UTC)
    assert source_date_epoch() == epoch

    system = GNNParsingSystem(include_timestamps=True)
    first = system.serialize(_parse_later(0), fmt)
    assert first == system.serialize(_parse_later(5), fmt)
    if fmt is not GNNFormat.PICKLE:
        assert epoch.isoformat() in first


@pytest.mark.parametrize("value", ["soon", "-1", "1.5"])
def test_malformed_source_date_epoch_is_rejected(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", value)
    with pytest.raises(ValueError, match="SOURCE_DATE_EPOCH"):
        source_date_epoch()
