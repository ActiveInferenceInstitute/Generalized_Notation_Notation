# Docs Tests

This directory contains tests that exercise documentation and roadmap contract
audits. These tests are intentionally small and should not write generated
documentation artifacts.

## Test Files

- `test_add_module_docstrings.py` — regression tests for `scripts/experiments/add_module_docstrings.py` (dry-run and write contracts).
- `test_capability_contracts.py` — capability-count contracts across repository docs.
- `test_check_external_links.py` — regression tests for `scripts/check_external_links.py` URL-capture helpers.
- `test_check_flag_parity.py` — regression tests for `scripts/check_flag_parity.py` (determinism, import pinning, static scan coverage).
- `test_cli_commands_documented.py` — every `gnn <command>` in a fenced documentation block must be a real CLI subcommand.
- `test_doc_accuracy_contracts.py` — doc-accuracy contracts (orchestrator line counts, stale-citation detection).
- `test_doc_contracts.py` — regression tests for source-backed documentation contracts.
- `test_doc_path_references_gate.py` — classification contracts for `scripts/check_doc_path_references.py`.
- `test_docs_audit.py` — tests for the `docs/development/docs_audit.py` helpers.
- `test_engine_count_gate.py` — render-engine count rules in `docs/development/docs_audit.py`.
- `test_setup_extras_documented.py` — every optional dependency group is documented in `docs/SETUP.md` with its exact pin, and root `SETUP_GUIDE.md` stays a pointer to it.
- `test_skill_contracts.py` — skill-documentation contract checks.
- `test_template_contracts.py` — the `docs/templates/` authoring templates and the README example validate as GNN documents.
- `test_zenodo_metadata.py` — keeps `.zenodo.json` consistent with `CITATION.cff` (one Zenodo license, per-path licensing in the notes).
