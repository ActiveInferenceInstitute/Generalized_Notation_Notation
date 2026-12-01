"""Variable constraints survive a round trip through the format readers.

A symbolic axis (``s[n_states]``) is recorded in the variable's
``dimension_references`` constraint. The XSD, ASN.1, PKL, Protobuf, Alloy, Z
and pickle readers rebuilt variables from ``MODEL_DATA`` without
``constraints``, so the declared size symbol was lost.
"""

from __future__ import annotations

import pytest

from gnn.parsers import GNNFormat, MarkdownGNNParser
from gnn.parsers.system import PARSER_REGISTRY, SERIALIZER_REGISTRY

SOURCE = """## ModelName
Symbolic Sizes

## StateSpaceBlock
s[n_states,1,type=float]
A[n_obs,n_states,type=float]
"""

#: Lean's payload follows the FEP_Formal bridge and carries no constraints.
FORMATS = sorted(
    (fmt for fmt in SERIALIZER_REGISTRY if fmt is not GNNFormat.LEAN),
    key=lambda fmt: fmt.value,
)


@pytest.mark.parametrize("fmt", FORMATS, ids=lambda fmt: fmt.value)
def test_dimension_references_survive(fmt: GNNFormat) -> None:
    parsed = MarkdownGNNParser().parse_string(SOURCE)
    assert parsed.success, parsed.errors
    text = SERIALIZER_REGISTRY[fmt]().serialize(parsed.model)
    restored = PARSER_REGISTRY[fmt]().parse_string(text)
    assert restored.success, restored.errors
    assert {v.name: v.constraints for v in restored.model.variables} == {
        "s": {"dimension_references": ["n_states", None]},
        "A": {"dimension_references": ["n_obs", "n_states"]},
    }
