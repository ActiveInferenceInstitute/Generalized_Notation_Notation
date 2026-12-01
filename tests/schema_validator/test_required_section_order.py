"""Missing-section errors come out in the contract's order on every run.

Both required-section checks used to iterate a ``set``, so the order of their
errors changed with ``PYTHONHASHSEED``; consumers that compare or hash the
error list saw spurious differences between identical runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from gnn.parsers.basic import validate_gnn_syntax
from gnn.schema.parser import REQUIRED_SECTIONS as SCHEMA_REQUIRED
from gnn.schema.parser import validate_required_sections
from gnn.schemas.section_contract import REQUIRED_SECTIONS

REPO = Path(__file__).resolve().parents[2]
ONLY_NAME = "## ModelName\nOrphan\n"

_PROBE = """
import json, sys
from gnn.parsers.basic import validate_gnn_syntax
from gnn.schema.parser import validate_required_sections
_, errors = validate_gnn_syntax(sys.argv[1], is_content=True)
parsed = [e.message for e in validate_required_sections(sys.argv[1])]
print(json.dumps([errors, parsed]))
"""


def test_compliance_errors_follow_the_section_contract() -> None:
    _, errors = validate_gnn_syntax(ONLY_NAME, is_content=True)
    missing = [
        error.removeprefix("Required section missing: ")
        for error in errors
        if error.startswith("Required section missing: ")
    ]
    expected = [section for section in REQUIRED_SECTIONS if section != "ModelName"]
    assert missing == expected


def test_schema_parser_errors_follow_document_order() -> None:
    messages = [error.message for error in validate_required_sections(ONLY_NAME)]
    assert messages == [
        "Missing required section: '## GNNSection'",
        "Missing required section: '## GNNVersionAndFlags'",
        "Missing required section: '## StateSpaceBlock'",
        "Missing required section: '## Connections'",
    ]
    assert len(messages) + 1 == len(SCHEMA_REQUIRED)


def test_error_order_is_independent_of_the_hash_seed() -> None:
    outputs = set()
    for seed in ("0", "1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        result = subprocess.run(
            [sys.executable, "-c", _PROBE, ONLY_NAME],
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
            cwd=REPO,
            env=env,
        )
        outputs.add(json.dumps(json.loads(result.stdout.strip().splitlines()[-1])))
    assert len(outputs) == 1
