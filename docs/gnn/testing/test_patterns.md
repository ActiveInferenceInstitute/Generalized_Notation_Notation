# GNN Test Patterns and Standards

Real conventions drawn from `tests/conftest.py`, `tests/runner.py`, and test files.

The binding rules are [.agent_rules/testing.md](../../../.agent_rules/testing.md)
and [tests/AGENTS.md](../../../tests/AGENTS.md); this page illustrates them.

## Real-Implementation Policy

- ✅ Import the installed `gnn.*` package and call public entry points.
- ✅ Use real authored models, temporary output roots and observable artifacts.
- ✅ Check what users depend on: malformed input fails with a useful diagnosis,
  requested backends are rendered, empty selections write nothing.
- ❌ Do not substitute the behavior under test (for example by patching the
  dependency whose absence or failure you claim to handle).
- ❌ Do not skip missing required imports or catch a whole test body as a skip.

pytest's `monkeypatch` fixture is used throughout the suite for process
boundaries — environment variables, `sys.argv`, working directory and the
paths a script reads — so that a test can point real code at a temporary tree.

## The Zero-Skip Contract

The policy above is not enforced by review alone. `tests/test_zero_skip_contracts.py`
enforces it mechanically: it walks every `test_*.py` under `tests/` and fails if the
file's text contains any skip-shaped token —

```text
pytest.skip(       pytest.importorskip(       pytest.xfail(
@pytest.mark.skip  @pytest.mark.skipif        @pytest.mark.xfail
```

The rationale is that a skipped test reports green while verifying nothing, so a missing
dependency silently becomes a coverage hole. The default suite must **fail explicitly**
instead of hiding an unavailable surface.

Tests that need software outside the Python environment declare it with a
registered `needs_*` marker (`needs_julia`, `needs_cmdstan`, `needs_torch`, …).
`tests/conftest.py` resolves each marker through the cached probes in
[`tests/helpers/toolchain_probes.py`](../../../tests/helpers/toolchain_probes.py),
adds a skip with the probe's reason when the toolchain is absent, and tags every
such test `toolchain`, which the default selection excludes. The file-level
escape hatch `DEFAULT_SKIP_ALLOWLIST` in the same contract module is currently
empty; adding a file to it is a deliberate, reviewable edit.

```python
# ✅ CORRECT — exercise the real surface and assert on real state
def test_audio_backend():
    from gnn.audio import check_audio_backends

    backends = check_audio_backends()
    assert "numpy" in backends
    # each backend may report available=False; that is a valid answer
    assert all("available" in status for status in backends.values())


# ❌ WRONG — substitute the dependency
@patch("gnn.audio.check_audio_backends", return_value={})
def test_audio_backend_missing(): ...


# ❌ WRONG — the zero-skip contract fails on this token
def test_audio_backend_optional():
    backends = pytest.importorskip("audio.backends")
```

## Pytest Markers

[`pytest.ini`](../../../pytest.ini) is the single registry (`--strict-markers`
rejects anything else). It defines two kinds:

| Kind | Markers |
|------|---------|
| Selection | `fast`, `slow`, `unit`, `integration`, `performance`, `core`, `recovery`, `main_orchestrator`, `jax_stack`, `uv`, `pipeline`, `mcp`, `ollama`, `env_heavy`, `toolchain` |
| Toolchain (`needs_*`) | `needs_julia`, `needs_julia_env`, `needs_torch`, `needs_torchlens`, `needs_lean`, `needs_lean_export`, `needs_cmdstan`, `needs_stanc`, `needs_pkl`, `needs_sklearn`, `needs_distributed`, `needs_cpomdp`, `needs_h3`, `needs_bnlearn`, `needs_thrml`, `needs_ray`, `needs_d2`, `needs_d2_cli`, `needs_pymdp`, `needs_ollama`, `needs_nonroot`, `needs_posix`, `needs_python315` |

The default unit selection is
`-m "not pipeline and not mcp and not ollama and not env_heavy and not toolchain"`
(see [run.sh](../../../run.sh)).

```bash
# Selective execution by marker
uv run --frozen --no-sync python -m pytest tests/ -m fast -q
uv run --frozen --no-sync python -m pytest tests/ -m "not slow and not toolchain" -q
uv run --frozen --no-sync python -m pytest tests/render -m needs_julia -q -rs
```

## Fixture Convention (conftest.py)

All shared fixtures live in `tests/conftest.py`. Note that the sample-data fixtures
synthesize their content into a temporary directory and tear it down afterwards — they do
**not** hand back a path into the `input/gnn_files/` corpus, so a test may write next to
the fixture file without disturbing the repository.

| Fixture | Scope | Description |
|---------|-------|-------------|
| `tmp_path` | function | Built-in pytest temp directory |
| `_auto_seed_rng` | function (autouse) | Seeds NumPy to 0 before every test, so runs are deterministic |
| `project_root` / `src_dir` / `test_dir` | session | Repository location anchors |
| `safe_filesystem` | function | Sandboxed filesystem helper with a `create_file()` API |
| `isolated_temp_dir` | function | Standalone temp directory |
| `temp_directories` | function | Named temp directories derived from `tmp_path` |
| `temp_output_dir` | function | Temp directory for output artifacts |
| `sample_gnn_file` | function | Temp `actinf_pomdp_agent.md` written by `_write_sample_gnn_markdown()` |
| `sample_gnn_files` | function | Two temp GNN files (`simple`, `second`) sharing a minimal POMDP schema |
| `test_data_dir` | function | Temp directory holding `samples/actinf_pomdp_agent.md` |
| `sample_gnn_spec` | function | Parsed-spec dictionary for renderer tests |
| `sample_markdown` / `sample_scala` | function | Raw source strings |
| `comprehensive_test_data` | function | Multi-file dataset built inside `isolated_temp_dir` |
| `test_render_module` | function | Real render-module surface exposing `render_gnn_spec()` |
| `test_mcp_tools` | function | Real MCP tool registry exposing `register_tool()` / `execute_tool()` |

## Resource Monitoring

`TestRunner` in `infrastructure/test_runner.py` wraps every test run with `ResourceMonitor`:

```python
# infrastructure/resource_monitor.py (via psutil if available)
class ResourceMonitor:
    def start_monitoring(self): ...  # spins up a thread tracking memory/CPU
    def stop_monitoring(self): ...
    def get_stats(self) -> dict:  # returns {"peak_memory_mb": float, "avg_cpu": float}
        ...
```

Defaults come from `ResourceMonitor.__init__`: `memory_limit_mb=2048` and
`cpu_limit_percent=80`. `TestExecutionConfig` in `infrastructure/test_config.py` carries
the same 2048 MB default and is the knob to change per run.

## Writing Tests

### Parametrize for matrix coverage

```python
# small_spec(T) builds a 2-state POMDP spec dict with num_timesteps=T
# (see tests/render/test_render_pytorch_renderer.py for a complete one).
@pytest.mark.parametrize("timesteps", [1, 7, 50])
def test_pytorch_render_keeps_horizon(timesteps, tmp_path):
    out = tmp_path / "model_pytorch.py"
    ok, message, _ = render_gnn_to_pytorch(small_spec(timesteps), out)
    assert ok, message
    assert f"T = {timesteps}" in out.read_text(), f"horizon lost for T={timesteps}"
```

### Descriptive assertions with context

```python
# ✅ Good — fails with enough context to diagnose
result = process_validation(gnn_dir, output_dir, verbose=True)
assert result is True, f"process_validation returned {result!r} — check {output_dir}"

# ❌ Bad — silent failure
assert process_validation(gnn_dir, output_dir)
```

### Optional dependency handling

Do not reach for `importorskip` here — the zero-skip contract rejects it. Test the part
of the surface that does not need the optional package. Rendering is pure code
generation, so a PyTorch renderer test never needs `torch` to be installed:

```python
def test_torch_rendering(tmp_path):
    # Rendering emits source text; it does not import torch.
    out = tmp_path / "model_pytorch.py"
    ok, message, _ = render_gnn_to_pytorch(small_spec(7), out)
    assert ok, message
    assert "import torch" in out.read_text()
```

When a test genuinely cannot run without software outside the Python environment (a Julia
toolchain, a running Ollama server), mark it with the matching `needs_*` marker rather
than a skip decorator.

## File Naming Conventions

| Pattern | Category |
|---------|----------|
| `test_*_overall.py` | Per-module system tests |
| `test_pipeline_*.py` | Pipeline orchestration |
| `test_execute_pymdp_*.py` | PyMDP simulation |
| `test_mcp_*.py` | MCP layer |
| `test_environment_*.py` | Environment setup |
| `test_*_integration.py` | Cross-module |

## Coverage Configuration

Runtime pytest settings live in `pytest.ini` at the repository root — the only pytest
configuration pytest reads; `pyproject.toml` carries no `[tool.pytest.ini_options]`
block. Markers are registered in `pytest.ini` (single source of truth, covered by
`--strict-markers`):

```ini
# pytest.ini
[pytest]
addopts =
    --strict-markers
    --strict-config
    --tb=short
    --durations=10
    --durations-min=1.0
    --maxfail=10
    -p no:randomly
    -p no:sugar
    -p no:stepwise
```

Coverage settings are in `pyproject.toml`, with the floor in the *report* section —
coverage.py ignores `fail_under` under `[tool.coverage.run]`:

```toml
# pyproject.toml
[tool.coverage.run]
source = ["src/gnn"]
omit = ["*/tests/*", "*/test_*", "*/__pycache__/*", "*/venv/*", "*/.venv/*"]

[tool.coverage.report]
fail_under = 75
```

Generate HTML report:

```bash
uv run --extra dev python -m pytest tests/ \
  --cov=gnn --cov-report=html --cov-report=term-missing -q
# → htmlcov/index.html
```

## See Also

- [testing/README.md](README.md) — test suite overview + category table
- [testing/mcp_audit.md](mcp_audit.md) — MCP audit anatomy
- [`tests/README.md`](../../../tests/README.md) — test infrastructure and layout
- [`tests/conftest.py`](../../../tests/conftest.py) — shared fixtures and `needs_*` resolution
- [`pytest.ini`](../../../pytest.ini) — registered markers and default options
- [`tests/test_zero_skip_contracts.py`](../../../tests/test_zero_skip_contracts.py) — the zero-skip contract and `DEFAULT_SKIP_ALLOWLIST`
