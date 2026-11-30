# Source documentation inventory

Use this inventory to find directories under `src/` that need a maintainer guide
or a README. Paths in the report are relative to the repository root.

## Contents

| File | Purpose |
|------|---------|
| [regenerate_src_doc_inventory.py](regenerate_src_doc_inventory.py) | Regenerates `src_folder_doc_inventory.md` from `src/` |
| [src_folder_doc_inventory.md](src_folder_doc_inventory.md) | Which `src/` dirs lack `AGENTS.md` / `README.md` |
| [agents_test_coverage_note.md](agents_test_coverage_note.md) | Notes on agent-related test coverage |

Run the inventory script from the repository root:

```bash
uv run --frozen --no-sync python docs/development/inventory/regenerate_src_doc_inventory.py
```

Use the [documentation audit](../README.md#documentation-audit-tooling) for links,
anchors, ownership claims, and directory scaffolding. [Documentation index](../../INDEX.md)

## Related

- [AGENTS.md](AGENTS.md) — technical signposting for this folder
