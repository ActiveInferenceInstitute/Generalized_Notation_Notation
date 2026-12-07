"""GNN symbols that public Institute repositories import directly.

Each case names a module and attribute that at least one public repository
in the ActiveInferenceInstitute organization imports (``from <module> import
<name>``), with those repositories listed beside it. The list comes from a
scan of every public repository's Python sources on 2026-12-06; see the
downstream registry (``docs/downstream/``) for how each repository pins GNN.

A failing case means a refactor removed or moved a symbol consumers rely on.
Keep a re-export at the old path, or record the move in CHANGELOG.md and file
a request to each listed repository before deleting the case.
"""

from __future__ import annotations

import importlib

import pytest

#: (module, attribute) -> public repositories importing it.
DOWNSTREAM_SYMBOLS: dict[tuple[str, str], tuple[str, ...]] = {
    ("gnn", "__version__"): (
        "ATLAS",
        "ActInf_RxInfer",
        "courses",
        "pymcp",
        "institute_website",
        "+14 more",
    ),
    ("gnn", "importers"): ("Active_InferAnts", "active_inference_battleship"),
    ("gnn.cli.commands", "run_validation_checks"): ("Step_By_Step_Active_Inference",),
    ("gnn.execute.pymdp", "execute_pymdp_simulation"): ("fep_formal",),
    ("gnn.execute.pymdp", "run_pymdp_simulation"): ("Active_Fedference",),
    ("gnn.execute.pymdp.simulation", "run_pymdp_simulation"): ("pymdp",),
    ("gnn.extract.pomdp_extractor", "extract_pomdp_from_file"): (
        "Step_By_Step_Active_Inference",
        "fep_formal",
    ),
    ("gnn.extract.pomdp_extractor", "extract_pomdp_from_content"): (
        "Step_By_Step_Active_Inference",
    ),
    ("gnn.extract.pomdp_state", "GNNExtractionError"): (
        "Step_By_Step_Active_Inference",
    ),
    ("gnn.importers", "ImporterPin"): ("Active_InferAnts", "ants"),
    ("gnn.importers", "PIN_SCHEMA"): ("pymdp",),
    ("gnn.importers", "PinError"): (
        "Active_Inference_Ontology",
        "active_inference_language_model",
    ),
    ("gnn.importers", "UPSTREAM_REPOSITORY"): ("pymdp",),
    ("gnn.importers", "check_importer"): ("ATLAS",),
    ("gnn.importers", "importer_variables"): ("active_fractal_rabbit",),
    ("gnn.importers", "read_pin"): (
        "Active_Cardference",
        "Active_Inference_Ontology",
        "COGANT",
        "active_fractal_rabbit",
        "active_inference_language_model",
        "pymdp",
    ),
    ("gnn.ontology.processor", "load_defined_ontology_terms"): (
        "Active_Inference_Ontology",
    ),
    ("gnn.parsers", "markdown_parser"): ("active_fractal_rabbit",),
    ("gnn.parsers", "parse_gnn_file_structured"): ("Step_By_Step_Active_Inference",),
    ("gnn.parsers.basic", "parse_gnn_formal"): (
        "ATLAS",
        "courses",
        "institute_website",
        "Start",
        "Symposium",
        "+8 more",
    ),
    ("gnn.parsers.basic", "validate_gnn_syntax"): (
        "ATLAS",
        "Active_Chessference",
        "courses",
        "institute_website",
        "Start",
        "+9 more",
    ),
    ("gnn.parsers.common", "ParseResult"): ("Active_Cardference",),
    ("gnn.parsers.markdown_parser", "MarkdownGNNParser"): (
        "ActInf_RxInfer",
        "ActiveBlockference",
        "Active_Cardference",
        "cognitive",
        "fundamentals",
        "pymdp",
        "+7 more",
    ),
    ("gnn.render.pomdp_processor", "POMDPRenderProcessor"): ("fep_formal",),
    ("gnn.render.processor", "render_gnn_spec"): ("fep_formal",),
    ("gnn.type_checker", "GNNTypeChecker"): (
        "ATLAS",
        "courses",
        "Journal_Utilities",
        "pymcp",
        "Start",
        "+10 more",
    ),
    ("gnn.type_checker.estimation", "GNNResourceEstimator"): ("Active_Chessference",),
    ("gnn.validation.consistency_checker", "check_consistency"): (
        "ActInf_RxInfer",
        "ActiveBlockference",
        "Active_Cardference",
        "cognitive",
        "fundamentals",
        "+1 more",
    ),
    ("gnn.validation.orientation", "check_b_orientation"): (
        "ActInf_RxInfer",
        "ActiveBlockference",
        "Active_Cardference",
        "cognitive",
        "fundamentals",
        "+1 more",
    ),
    ("gnn.validation.semantic_validator", "SemanticValidator"): (
        "ActInf_RxInfer",
        "ActiveBlockference",
        "Active_Cardference",
        "cognitive",
        "fundamentals",
        "+1 more",
    ),
}


@pytest.mark.parametrize(
    ("module", "attribute"),
    sorted(DOWNSTREAM_SYMBOLS),
    ids=[f"{m}:{a}" for m, a in sorted(DOWNSTREAM_SYMBOLS)],
)
def test_downstream_symbol_resolves(module: str, attribute: str) -> None:
    consumers = ", ".join(DOWNSTREAM_SYMBOLS[(module, attribute)])
    imported = importlib.import_module(module)
    if not hasattr(imported, attribute):
        # ``from package import submodule`` also resolves a submodule.
        try:
            importlib.import_module(f"{module}.{attribute}")
        except ModuleNotFoundError:
            pass
    assert hasattr(imported, attribute), (
        f"{module}.{attribute} is imported by {consumers}; keep a re-export "
        "or file a request to those repositories before removing it"
    )
