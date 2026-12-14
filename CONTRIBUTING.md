# Contributing to Generalized Notation Notation (GNN)

Thank you for your interest in contributing to GNN! This project benefits from contributions of all kinds — from bug reports and documentation improvements to new pipeline modules and framework integrations.

## Getting Started

### Prerequisites

- **Python 3.12–3.14** for the package. Use Python 3.14 for the default development profile.
- **uv 0.13.6** to reproduce CI's package-manager version. See the [setup guide](docs/SETUP.md) for installation.
- **Git** for version control
- **just** for the recipe examples. The [local merge gate](#local-merge-qualification) use uv directly.

### Setup

```bash
# Fork and clone the repository
git clone https://github.com/<your-username>/Generalized_Notation_Notation.git
cd Generalized_Notation_Notation

# Install dependencies
uv sync --frozen --extra dev --python 3.14

# Install pre-commit hooks
uv run --frozen --no-sync pre-commit install

# Run the fast development test selection
just test
```

See [docs/SETUP.md](docs/SETUP.md) for detailed installation instructions including optional dependency groups.

## How to Contribute

### Reporting Bugs

1. Search [existing issues](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/issues) first.
2. If no existing issue matches, open a new one with:
   - A clear, descriptive title
   - Steps to reproduce
   - Expected vs. actual behavior
   - Python version, OS, and relevant dependency versions

### Suggesting Features

Open a [GitHub Discussion](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/discussions) or issue describing:
- The problem the feature would solve
- Your proposed approach
- Any relevant examples or references

### Submitting Code Changes

1. **Fork** the repository and create a feature branch:

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes** following the conventions below.
3. **Run the development tests** while working:

   ```bash
   just test
   ```

4. **Commit** with clear, descriptive messages:

   ```bash
   git commit -m "Add support for new matrix type in GNN parser"
   ```

5. **Qualify the clean commit locally** using the [merge gate](#local-merge-qualification).
   Push to your fork and open a pull request against `main` with the results.

## Code Conventions

### Architecture

All pipeline modules follow the **thin orchestrator pattern**:
- **Numbered scripts** (`src/gnn/N_*.py`): Handle CLI args, logging, and delegation only (<150 lines)
- **Module directories** (`src/gnn/<module>/`): Contain the domain logic, usually in `processor.py` or a `processor/` package, with the public API in `__init__.py`

### Code Standards

- **Type hints** for all public functions
- **Exit codes**: 0 = success, 1 = error, 2 = warnings
- Tests exercise real code paths and real data dependencies
- Follow existing patterns — read neighboring modules before writing new ones

### Module Structure

A pipeline step module usually has this layout:

```text
src/gnn/<module>/
  __init__.py      # Public API
  processor.py     # Core logic (a processor/ package in render/ and execute/)
  AGENTS.md        # Module documentation
  mcp.py           # MCP tool registration (if applicable)
```

Some steps keep their entry point elsewhere: `validation/` exports
`process_validation` from `__init__.py` and `model_registry/` from
`registry.py`. Read the module's `AGENTS.md` before adding files.

### Testing

- Tests go in `tests/<module>/test_*.py` (one subdirectory per module, e.g. `tests/gnn/`, `tests/render/`)
- Run module-specific tests: `uv run pytest tests/gnn/ -v`
- Check coverage: `uv run pytest --cov=src/gnn --cov-report=term-missing`
- Aim for >80% test coverage on new code
- Optional local shortcut: `just test-quick` runs the default selection without
  its 43 `@pytest.mark.slow` tests (79 are marked slow tree-wide; the rest
  already fall outside the default markers). It is opt-in: `just test`,
  `./run.sh test` and `./run.sh gates` still run every slow test. On the
  2026-12-07 single-process baseline the slow share included 228 s for one
  discrete-model end-to-end test and 14–48 s for each RxInfer analysis test.

### Documentation

- Update `AGENTS.md` in the relevant module directory
- If adding a pipeline step, update `AGENTS.md`, `DOCS.md`, and `README.md`
- Use concrete examples and real outputs over promotional language

### Local merge qualification

The [verification contract](AGENTS.md#current-verification) defines ordinary
merge qualification. From a clean checkout of the committed candidate on the
default Python 3.14 profile, run:

```bash
git rev-parse HEAD
./run.sh gates
```

The command syncs the frozen development environment and runs the aggregate
gate. Record the reviewed base, tested commit, tool versions and outcomes in
the PR. For workflow YAML edits, also run `actionlint .github/workflows/*.yml`.
Use the relevant [test profiles](docs/testing/README.md) for changes that affect
pipeline, MCP, or native backend contracts. GitHub Actions provides
[supplemental checks](.github/workflows/README.md).

## Pull Request Guidelines

- Keep PRs focused on a single change
- Include a description of what changed and why
- Reference any related issues (e.g., "Fixes #42")
- Include passing local gate results for the exact commit before requesting merge
- Update documentation if your change affects user-facing behavior

## Style Guide

Follow the project [Style Guide](docs/style_guide.md) for formatting and naming conventions. Key points:
- Python code follows PEP 8
- GNN files use Markdown with structured sections (see [GNN Syntax](docs/gnn/reference/gnn_syntax.md))
- Commit messages should be imperative ("Add feature" not "Added feature")

## Security

### Security considerations

If you discover a security vulnerability, please follow the reporting process in [SECURITY.md](SECURITY.md). Do **not** open a public issue for security vulnerabilities.

## Code of Conduct

Please review and follow our [Code of Conduct](CODE_OF_CONDUCT.md). We are committed to providing a welcoming and inclusive experience for everyone.

## Recognition

Contributors are recognized in [release notes](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases), the [CHANGELOG](CHANGELOG.md), and the [contributors graph](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/graphs/contributors).

## Questions?

- Check the [documentation](docs/)
- Open a [GitHub Discussion](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/discussions)
- See [SUPPORT.md](SUPPORT.md) for additional help channels
