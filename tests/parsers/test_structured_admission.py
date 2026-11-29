"""Public parsing and conversion controls for canonical structured models."""

import io
from pathlib import Path

import pytest

from gnn.parsers import GNNFormat, GNNParsingSystem
from gnn.parsers.common import ParseError
from gnn.parsers.unified_parser import UnifiedGNNParser


@pytest.mark.parametrize(
    ("kind", "duplicate"),
    [
        (GNNFormat.JSON, '{"model_name":"first","model_name":"last"}'),
        (GNNFormat.YAML, "model_name: first\nmodel_name: last\n"),
    ],
)
def test_duplicate_key_is_rejected_only_in_strict_mode(kind, duplicate):
    legacy = GNNParsingSystem().parse_string(duplicate, kind)
    strict = GNNParsingSystem(strict_structured=True).parse_string(duplicate, kind)
    assert legacy.success and legacy.model.model_name == "last"
    assert not strict.success
    assert "Duplicate structured model key: model_name" in strict.errors[0]


@pytest.mark.parametrize("kind", [GNNFormat.JSON, GNNFormat.YAML])
def test_strict_admission_accepts_canonical_serialization(kind):
    system = GNNParsingSystem(strict_structured=True)
    result = system.parse_string(
        '{"model_name":"label","variables":[{"name":"s","dimensions":[2]}],'
        '"parameters":[{"name":"s","value":[0.75,0.25]}]}',
        GNNFormat.JSON,
    )
    assert result.success, result.errors
    restored = system.parse_string(system.serialize(result.model, kind), kind)
    assert restored.success, restored.errors
    assert restored.model.model_name == "label"
    assert restored.model.variables[0].dimensions == [2]
    assert restored.model.parameters[0].value == [0.75, 0.25]


@pytest.mark.parametrize(
    ("suffix", "content", "diagnostic"),
    [
        (".json", '{"unrelated":17}', "Unknown structured model fields: unrelated"),
        (".yaml", "unrelated: 17", "Unknown structured model fields: unrelated"),
        (
            ".json",
            '{"model_name": "x", "extensions": {"rate": 1e999}}',
            "must be finite",
        ),
        (
            ".yaml",
            "model_name: x\nvariables:\n - name: s\n   type: bad",
            "variables[0].type",
        ),
        (
            ".yaml",
            "model_name: x\nextensions:\n  options:\n    rate: 1\n    rate: 2",
            "Duplicate structured model key: rate",
        ),
    ],
)
def test_strict_file_refusal_preserves_existing_destination(
    tmp_path, suffix, content, diagnostic
):
    source = tmp_path / f"source{suffix}"
    source.write_text(content, encoding="utf-8")
    destination = tmp_path / "prior.json"
    destination.write_bytes(b"prior verified output")

    system = GNNParsingSystem(strict_structured=True)
    result = system.parse_file(source)
    assert not result.success
    assert diagnostic in result.errors[0]
    with pytest.raises(ParseError):
        system.convert_file(source, destination)
    assert destination.read_bytes() == b"prior verified output"


def test_content_sniff_reads_a_bounded_unicode_prefix(monkeypatch):
    content = "# GNN example — モデル\r\n" * 150
    sizes = []

    class PrefixStream(io.StringIO):
        def read(self, size=-1):
            sizes.append(size)
            return super().read(size)

    def open_prefix(_path, *, encoding, errors):
        assert encoding == "utf-8" and errors == "ignore"
        return PrefixStream(content)

    monkeypatch.setattr(Path, "open", open_prefix)
    assert (
        UnifiedGNNParser()._detect_format_from_content(Path("unknown"))
        == GNNFormat.MARKDOWN
    )
    assert sizes == [2000]
