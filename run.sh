#!/usr/bin/env bash
# run.sh — front door for GeneralizedNotationNotation (GNN).
#
# Modes:
#   (no arg)   alias for `gates`
#   gates      the canonical gate: ruff format --check, ruff check, mypy,
#              docs/terminology/doc-contract and capability-contract audits,
#              pytest under the coverage floor, the MCP
#              functional surface plus a full-tree collection check, and the
#              v3 orchestration acceptance gate and repository custody checks.
#   repository the repository custody checks also run by local-gates.yml
#   sync       uv sync --frozen --extra dev
#   lint       ruff check (src/gnn, scripts, tests, docs, interop) + ruff
#              format --check (src, scripts, tests, docs)
#   type       mypy src/gnn, tests/helpers and the release-gate script
#   test       pytest with the repository's default selection
#   coverage   pytest with the coverage report and the configured floor
#   docs       documentation, terminology and capability-contract audits
#   contracts  MCP functional surface plus a full-tree collection check
#   acceptance v3 orchestration acceptance gate
#   preflight  deterministic release checks before full qualification
#   help       this text
#
# The coverage floor lives once, in pyproject.toml [tool.coverage.report]
# fail_under (coverage.py ignores the key under [tool.coverage.run]).
set -euo pipefail

# The gate is qualified on one uv release. `required-version` in pyproject.toml
# (or uv.toml) is the wider install compatibility floor; this is the version the
# gate actually tests. Keep it in sync with the CI setup-uv pin.
UV_GATE_VERSION="0.13.6"

check_uv_version() {
    local have
    have="$(command -v uv >/dev/null 2>&1 && uv --version 2>/dev/null | awk '{print $2}')"
    if [ -z "$have" ]; then
        echo "gate requires uv ${UV_GATE_VERSION}, found none on PATH" >&2
        echo "install it from https://docs.astral.sh/uv/ and retry" >&2
        exit 127
    fi
    if [ "$have" != "$UV_GATE_VERSION" ]; then
        echo "gate requires uv ${UV_GATE_VERSION}, found ${have} — run \`uv self update --version ${UV_GATE_VERSION}\` or use the pinned toolchain (e.g. \`uv tool run --from uv==${UV_GATE_VERSION} uv run ...\`)" >&2
        echo "the compatibility floor is declared by required-version; this gate tests ${UV_GATE_VERSION}" >&2
        exit 2
    fi
}

check_uv_version

cd "$(dirname "$0")"

# Match the `quality` job env in .github/workflows/ci.yml so a local gate run
# and the CI gate are the same evidence class: a fixed hash seed keeps dict and
# set iteration order stable, which JSON outputs and test order can observe,
# and `src` on the path matches the editable-package layout CI imports from.
# The entry is absolute: a child process that a test starts in another working
# directory must still import this checkout's `gnn`, not whichever checkout an
# editable install or a relative `src` would resolve to from there.
export PYTHONHASHSEED=0
PYTHONPATH="$(pwd -P)/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH

need_uv() {
    command -v uv >/dev/null || {
        echo "uv required (https://docs.astral.sh/uv/)" >&2
        exit 127
    }
}

# One frozen install, then `--no-sync` for every step: re-resolving per step is
# how a gate silently drifts from the lock the CI lane installed.
environment_synced=false
sync_env() {
    if "$environment_synced"; then
        return
    fi
    need_uv
    uv sync --frozen --extra dev
    environment_synced=true
}

# Selection CI uses for the parallel suite: runtime-gate integration groups
# (pipeline contracts, MCP module discovery) stay out of the bounded gate, along
# with the Ollama daemon, venv-mutating and external-toolchain groups.
PYTEST_SELECT=(-m "not pipeline and not mcp and not ollama and not env_heavy and not toolchain")

# pytest-xdist ships in the dev group; the worksteal distribution is what CI uses.
PYTEST_PARALLEL=(-n auto --dist worksteal)

gate_lint() {
    sync_env
    uv run --frozen --no-sync ruff format --check src scripts tests docs
    # `interop/gnn_bootstrap.py` is the reviewed pre-import bootstrap whose bytes
    # consumers hash, so it is lint-checked but never reformatted here; the
    # import block must stay sorted (I001).
    uv run --frozen --no-sync ruff check src/gnn scripts tests docs interop
}

gate_type() {
    sync_env
    uv run --frozen --no-sync mypy src/gnn tests/helpers .github/release_gate.py --show-error-codes
}

gate_test() {
    sync_env
    uv run --frozen --no-sync python -m pytest tests/ "${PYTEST_SELECT[@]}" \
        "${PYTEST_PARALLEL[@]}" -q --tb=short "$@"
}

gate_coverage() {
    sync_env
    uv run --frozen --no-sync python -m pytest tests/ "${PYTEST_SELECT[@]}" \
        "${PYTEST_PARALLEL[@]}" -q --tb=short \
        --cov=gnn --cov-report=term-missing "$@"
}

gate_docs() {
    sync_env
    uv run --frozen --no-sync python docs/development/docs_audit.py \
        --strict --check-anchors --no-write
    uv run --frozen --no-sync python scripts/check_repo_terminology.py --strict
    uv run --frozen --no-sync python scripts/check_maintained_doc_terms.py --strict
    uv run --frozen --no-sync python scripts/check_gnn_doc_patterns.py --strict
    uv run --frozen --no-sync python scripts/check_doc_contracts.py --strict
    uv run --frozen --no-sync python scripts/check_capability_contracts.py --strict
    # The downstream registry exists twice (prose + JSON); this keeps the two
    # forms one artifact. Errors only: a commit-only pin is a recorded warning
    # until that repository adopts the canonical pin schema.
    uv run --frozen --no-sync python scripts/check_importer_registry.py
}

gate_contracts() {
    sync_env
    # Same files the ci.yml `quality` job's "Functional MCP and capability PR
    # gate" step runs; `mcp` is marker-excluded from the unit selection above,
    # so these are the only place the MCP surface is exercised in the gate.
    uv run --frozen --no-sync python -m pytest \
        tests/mcp/test_mcp_functional.py \
        tests/mcp/test_mcp_http_auth.py \
        tests/mcp/test_transport_reliability.py \
        tests/render/test_framework_availability.py \
        tests/docs/test_capability_contracts.py \
        -q --tb=short -rs "$@"
    # Collection must stay importable across the whole tree (the `quality`
    # job's collect-only step); a collection error fails here, not in CI.
    uv run --frozen --no-sync python -m pytest --collect-only tests/ -q --tb=no \
        -m "not ollama" >/dev/null
}

gate_acceptance() {
    sync_env
    uv run --frozen --no-sync python scripts/run_v3_orchestration_acceptance.py --strict
}

gate_repository() {
    sync_env
    uv run --frozen --no-sync python scripts/check_manuscript_tokens.py --strict
    uv run --frozen --no-sync python scripts/z_verify_fresh_render.py --committed-only
    uv run --frozen --no-sync python scripts/check_hydrated_prose.py
    uv run --frozen --no-sync python -m pytest tests/test_manuscript_figure_freshness.py -q -p no:cacheprovider
    uv run --frozen --no-sync python scripts/check_mcp_skills_health.py --strict
    uv run --frozen --no-sync lint-imports
    uv run --frozen --no-sync python scripts/check_thin_orchestrators.py
    uv run --frozen --no-sync python scripts/check_stdlib_shadow_guard.py
    uv run --frozen --no-sync python scripts/check_ontology_pin.py
    uv run --frozen --no-sync python scripts/check_flag_parity.py
    uv run --frozen --no-sync python scripts/check_dep_hygiene.py
    uv run --frozen --no-sync python scripts/audit_validate_surface.py
    uv run --frozen --no-sync python scripts/check_doc_path_references.py
}

gate_preflight() {
    sync_env
    uv run --frozen --no-sync python -m pytest \
        tests/utils/test_argument_and_dependency_contracts.py::test_exit_code_contract_docs_use_canonical_wording -q --no-cov
    gate_type
    gate_docs
    uv run --frozen --no-sync python scripts/check_flag_parity.py
    uv run --frozen --no-sync python scripts/check_thin_orchestrators.py
    uv run --frozen --no-sync python -m unittest discover -s .github -p test_release_gate.py -v
    uv run --frozen --no-sync python -m pytest \
        tests/pipeline/test_direct_entrypoint_imports.py tests/docs/test_doc_accuracy_contracts.py -q --no-cov
}

gate_all() {
    echo "== gate: ruff format --check + ruff check =="
    gate_lint
    echo "== gate: mypy =="
    gate_type
    echo "== gate: docs / terminology / capability contracts =="
    gate_docs
    echo "== gate: repository custody =="
    gate_repository
    echo "== gate: pytest + coverage floor =="
    gate_coverage
    echo "== gate: MCP functional surface + collection =="
    gate_contracts
    echo "== gate: v3 orchestration acceptance =="
    gate_acceptance
    echo "== gate: green =="
}

mode="${1:-gates}"
if (($#)); then shift; fi
case "$mode" in
  gates)      gate_all ;;
  repository) gate_repository ;;
  sync)       sync_env ;;
  lint)       gate_lint ;;
  type)       gate_type ;;
  test)       gate_test "$@" ;;
  coverage)   gate_coverage "$@" ;;
  docs)       gate_docs ;;
  contracts)  gate_contracts "$@" ;;
  acceptance) gate_acceptance ;;
  preflight)  gate_preflight ;;
  help|-h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' ;;
  *) echo "Usage: $0 {gates|repository|sync|lint|type|test|coverage|docs|contracts|acceptance|preflight|help}" >&2; exit 2 ;;
esac
