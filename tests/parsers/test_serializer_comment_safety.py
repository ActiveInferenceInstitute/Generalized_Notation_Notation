"""A multi-line annotation stays inside comments in every serialization.

Six serializers wrote only the first annotation line inside a line comment
(Lean ``--``, Z ``%``, Protobuf ``//``, PKL ``///``, BNF and EBNF ``#``), so
the following lines became code. Block comments could be closed early by a
``*/``, ``*)``, ``-}`` or ``-->`` in the annotation, including inside the
embedded ``MODEL_DATA`` JSON.

For every registered serializer this test strips the target language's
comments, string literals and documentation elements with a small lexer and
asserts that no annotation line is left in the remaining code. Data formats
(JSON, YAML, XML, pickle, Markdown) must hold the annotation as one value or
section. Every format must also read the annotation back unchanged.
"""

from __future__ import annotations

import base64
import io
import json
import re
import tokenize
import xml.etree.ElementTree as ET  # nosec B405 - parses test output only
from dataclasses import dataclass
from typing import Any, Callable

import pytest
import yaml

from gnn.parsers.binary_parser import safe_pickle_loads
from gnn.parsers.common import (
    Connection,
    DataType,
    Equation,
    GNNFormat,
    GNNInternalRepresentation,
    Parameter,
    Variable,
)
from gnn.parsers.system import PARSER_REGISTRY, SERIALIZER_REGISTRY

MARKERS = ("LEAK_ONE", "LEAK_TWO", "LEAK_THREE", "LEAK_FOUR", "LEAK_FIVE")
ANNOTATION = "\n".join(
    [
        "LEAK_ONE: the first annotation line.",
        "LEAK_TWO = 2; x := 3 -- a line that reads as code",
        "",
        '  LEAK_THREE keeps "quotes", a backslash \\ and its indent',
        # A marker follows every closer, so an early close leaks a marker.
        "LEAK_FOUR */ LEAK_FOUR *) LEAK_FOUR -} LEAK_FOUR \\<close> LEAK_FOUR"
        " › LEAK_FOUR ]]> &amp; <tag> --> LEAK_FOUR",
        "LEAK_FIVE opens /* (* {- <!-- \\<open> ‹ @{term x}",
    ]
)


@dataclass(frozen=True)
class Lexicon:
    """Comment, string and documentation delimiters of one target language."""

    line: tuple[str, ...] = ()
    blocks: tuple[tuple[str, str], ...] = ()
    nested: bool = True
    quote: str | None = '"'
    doubled_quote: bool = False
    multiline_strings: bool = False
    strings_in_comments: bool = False
    line_comment_ends_at: str | None = None


def _skip_string(text: str, start: int, lexicon: Lexicon) -> int:
    quote = lexicon.quote or '"'
    index = start + len(quote)
    while index < len(text):
        char = text[index]
        if char == "\n" and not lexicon.multiline_strings:
            raise AssertionError(f"string literal broken by a newline at {start}")
        if lexicon.doubled_quote and text.startswith(quote * 2, index):
            index += 2
            continue
        if not lexicon.doubled_quote and char == "\\":
            index += 2
            continue
        if text.startswith(quote, index):
            return index + len(quote)
        index += 1
    raise AssertionError(f"unterminated string literal at {start}")


def _skip_block(text: str, start: int, opener: str, closer: str, lex: Lexicon) -> int:
    depth = 1
    index = start + len(opener)
    while index < len(text):
        if lex.strings_in_comments and lex.quote and text.startswith(lex.quote, index):
            index = _skip_string(text, index, lex)
            continue
        if text.startswith(closer, index):
            depth -= 1
            index += len(closer)
            if depth == 0:
                return index
            continue
        if lex.nested and text.startswith(opener, index):
            depth += 1
            index += len(opener)
            continue
        index += 1
    raise AssertionError(f"unterminated {opener} comment at {start}")


def code_only(text: str, lexicon: Lexicon) -> str:
    """Return ``text`` with comments, strings and documentation blanked."""
    kept: list[str] = []
    index = 0
    while index < len(text):
        line = next((p for p in lexicon.line if re.match(p, text[index:])), None)
        if line is not None:
            end = text.find("\n", index)
            end = len(text) if end == -1 else end
            if lexicon.line_comment_ends_at is not None:
                stop = text.find(lexicon.line_comment_ends_at, index + 2, end)
                if stop != -1:
                    end = stop + len(lexicon.line_comment_ends_at)
            kept.append(" ")
            index = end
            continue
        block = next((b for b in lexicon.blocks if text.startswith(b[0], index)), None)
        if block is not None:
            index = _skip_block(text, index, block[0], block[1], lexicon)
            kept.append(" ")
            continue
        if lexicon.quote and text.startswith(lexicon.quote, index):
            index = _skip_string(text, index, lexicon)
            kept.append(" ")
            continue
        kept.append(text[index])
        index += 1
    return "".join(kept)


LEXICONS: dict[GNNFormat, Lexicon] = {
    GNNFormat.LEAN: Lexicon(
        line=("--",), blocks=(("/-", "-/"),), multiline_strings=True
    ),
    GNNFormat.COQ: Lexicon(
        blocks=(("(*", "*)"),),
        doubled_quote=True,
        multiline_strings=True,
        strings_in_comments=True,
    ),
    GNNFormat.ISABELLE: Lexicon(
        blocks=(("(*", "*)"), ("\\<open>", "\\<close>"), ("‹", "›")),
        multiline_strings=True,
    ),
    GNNFormat.MAXIMA: Lexicon(blocks=(("/*", "*/"),)),
    GNNFormat.SCALA: Lexicon(line=("//",), blocks=(("/*", "*/"),)),
    GNNFormat.HASKELL: Lexicon(
        line=(r"--+(?![!#$%&*+./<=>?@\\^|~:])",), blocks=(("{-", "-}"),)
    ),
    GNNFormat.AGDA: Lexicon(line=("--",), blocks=(("{-", "-}"),)),
    GNNFormat.TLA_PLUS: Lexicon(line=(r"\\\*",), blocks=(("(*", "*)"),)),
    GNNFormat.Z_NOTATION: Lexicon(line=("%",), quote=None),
    GNNFormat.ALLOY: Lexicon(line=("//", "--"), blocks=(("/*", "*/"),), nested=False),
    GNNFormat.ASN1: Lexicon(
        line=("--",),
        blocks=(("/*", "*/"),),
        doubled_quote=True,
        multiline_strings=True,
        line_comment_ends_at="--",
    ),
    GNNFormat.PROTOBUF: Lexicon(line=("//",), blocks=(("/*", "*/"),), nested=False),
    GNNFormat.PKL: Lexicon(line=("//",), blocks=(("/*", "*/"),), nested=False),
    GNNFormat.BNF: Lexicon(line=("#",)),
    GNNFormat.EBNF: Lexicon(line=("#",)),
}


def _marker_free(text: str) -> None:
    leaked = [marker for marker in MARKERS if marker in text]
    assert not leaked, f"annotation lines outside comments: {leaked}"


def _strings_with_markers(value: Any, path: tuple[Any, ...] = ()) -> list[Any]:
    if isinstance(value, str):
        return [path] if any(marker in value for marker in MARKERS) else []
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return []
    return [
        hit for key, item in items for hit in _strings_with_markers(item, (*path, key))
    ]


def _check_document(data: Any) -> None:
    assert data["annotation"] == ANNOTATION
    assert _strings_with_markers(data) == [("annotation",)]


def _check_python(text: str) -> None:
    compile(text, "<serialized model>", "exec")
    tokens = tokenize.generate_tokens(io.StringIO(text).readline)
    code = " ".join(
        token.string
        for token in tokens
        if token.type not in (tokenize.COMMENT, tokenize.STRING)
    )
    _marker_free(code)


def _check_xml(text: str, documentation: Callable[[ET.Element], bool]) -> None:
    root = ET.fromstring(text)  # nosec B314 - serializer output under test
    for element in root.iter():
        values = list(element.attrib.values()) + [element.tail or ""]
        if not documentation(element):
            values.append(element.text or "")
        _marker_free(" ".join(values))


def _check_markdown(text: str) -> None:
    sections = re.split(r"(?m)^## ", text)
    for section in sections:
        if not section.startswith("ModelAnnotation\n"):
            _marker_free(section)


def _check_format(fmt: GNNFormat, text: str) -> None:
    if fmt in LEXICONS:
        _marker_free(code_only(text, LEXICONS[fmt]))
    elif fmt is GNNFormat.PYTHON:
        _check_python(text)
    elif fmt is GNNFormat.JSON:
        _check_document(json.loads(text))
    elif fmt is GNNFormat.YAML:
        _check_document(yaml.safe_load(text))
    elif fmt is GNNFormat.PICKLE:
        _check_document(safe_pickle_loads(base64.b64decode(text)))
    elif fmt is GNNFormat.XML:
        _check_xml(text, lambda element: element.tag == "annotation")
        root = ET.fromstring(text)  # nosec B314 - serializer output under test
        assert root.findtext("metadata/annotation") == ANNOTATION
    elif fmt is GNNFormat.XSD:
        _check_xml(text, lambda element: element.tag.endswith("}documentation"))
    elif fmt is GNNFormat.MARKDOWN:
        _check_markdown(text)
    else:  # pragma: no cover - guarded by test_every_serializer_has_a_check
        raise AssertionError(f"no comment check for {fmt.value}")


def _model() -> GNNInternalRepresentation:
    return GNNInternalRepresentation(
        model_name="Annotated Model",
        annotation=ANNOTATION,
        variables=[
            Variable(name="s", dimensions=[2, 1], data_type=DataType.FLOAT),
            Variable(name="o", dimensions=[2], data_type=DataType.INTEGER),
        ],
        connections=[Connection(source_variables=["s"], target_variables=["o"])],
        parameters=[Parameter(name="s", value=[[0.5], [0.5]])],
        equations=[Equation(content="o = A s */ (* multi-line\nequation *)")],
    )


FORMATS = sorted(SERIALIZER_REGISTRY, key=lambda fmt: fmt.value)


def test_every_serializer_has_a_check() -> None:
    handled = set(LEXICONS) | {
        GNNFormat.PYTHON,
        GNNFormat.JSON,
        GNNFormat.YAML,
        GNNFormat.PICKLE,
        GNNFormat.XML,
        GNNFormat.XSD,
        GNNFormat.MARKDOWN,
    }
    assert set(SERIALIZER_REGISTRY) <= handled


@pytest.mark.parametrize("fmt", FORMATS, ids=lambda fmt: fmt.value)
def test_multiline_annotation_stays_in_comments(fmt: GNNFormat) -> None:
    text = SERIALIZER_REGISTRY[fmt]().serialize(_model())
    _check_format(fmt, text)

    restored = PARSER_REGISTRY[fmt]().parse_string(text)
    assert restored.success, restored.errors
    assert restored.model.annotation == ANNOTATION


@pytest.mark.parametrize(
    ("lexicon", "text"),
    [
        (LEXICONS[GNNFormat.LEAN], "-- LEAK_ONE\nLEAK_TWO"),
        (LEXICONS[GNNFormat.COQ], '(* "LEAK_ONE *) LEAK_TWO" *) LEAK_THREE'),
        (LEXICONS[GNNFormat.MAXIMA], "/* LEAK_ONE */ LEAK_TWO */"),
        (LEXICONS[GNNFormat.ASN1], "-- LEAK_ONE -- LEAK_TWO"),
        (LEXICONS[GNNFormat.HASKELL], "x --> LEAK_ONE"),
    ],
)
def test_lexer_reports_leaked_lines(lexicon: Lexicon, text: str) -> None:
    with pytest.raises(AssertionError):
        _marker_free(code_only(text, lexicon))


@pytest.mark.parametrize("escape_quotes", [False, True])
def test_comment_safe_json_keeps_the_value(escape_quotes: bool) -> None:
    from gnn.parsers.base_serializer import comment_safe_json

    value = {
        "text": 'a */*) (* /* {- -} --- --> "q" \\" \\\\',
        "numbers": [-1, -2.5, {"n": -3}],
    }
    encoded = comment_safe_json(value, escape_quotes=escape_quotes)
    assert json.loads(encoded) == value
    for token in ("/*", "*/", "(*", "*)", "{-", "-}", "--"):
        assert token not in encoded
    if escape_quotes:
        assert '\\"' not in re.findall(r"\\.", encoded)


@pytest.mark.parametrize("fmt", [GNNFormat.PKL, GNNFormat.PROTOBUF], ids=str)
def test_braces_balance_outside_comments(fmt: GNNFormat) -> None:
    code = code_only(SERIALIZER_REGISTRY[fmt]().serialize(_model()), LEXICONS[fmt])
    assert "{{" not in code and "}}" not in code
    depth = 0
    for char in code:
        depth += {"{": 1, "}": -1}.get(char, 0)
        assert depth >= 0
    assert depth == 0
