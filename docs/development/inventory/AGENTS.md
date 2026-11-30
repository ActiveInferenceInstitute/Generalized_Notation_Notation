# Source documentation inventory — agent guide

## Overview

Regenerate the source documentation inventory after changing the package layout
or its README and AGENTS files. Use the report's repository-relative paths to
find the affected directories.

## Contents

- `regenerate_src_doc_inventory.py` — scans `src/` for package-like directories missing `AGENTS.md` or `README.md`
- `src_folder_doc_inventory.md` — output of that script (regenerate after structural changes)
- `agents_test_coverage_note.md` — supplementary notes

## Usage

From repository root:

```bash
uv run --frozen --no-sync python docs/development/inventory/regenerate_src_doc_inventory.py
```

Run the full-repository Markdown link and pairing audits separately. [Audit tool](../docs_audit.py)

## Related

- [README.md](README.md) — directory overview
- [../AGENTS.md](../AGENTS.md) — development documentation module
