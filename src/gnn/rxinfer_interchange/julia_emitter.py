"""Deterministic Julia emission for the validated GraphSpec interchange."""

from __future__ import annotations

import logging
import re
from typing import Final

from .graphspec import (
    GraphSpec,
)

logger = logging.getLogger(__name__)


_JOINT_STATE_LIMIT: Final[int] = 65_536
_JOINT_EMISSION_LIMIT: Final[int] = 1_048_576

_JULIA_RESERVED: Final[frozenset[str]] = frozenset(
    {
        "abstract",
        "as",
        "baremodule",
        "begin",
        "break",
        "catch",
        "const",
        "continue",
        "do",
        "else",
        "elseif",
        "end",
        "export",
        "false",
        "finally",
        "for",
        "function",
        "global",
        "if",
        "import",
        "in",
        "let",
        "local",
        "macro",
        "module",
        "mutable",
        "new",
        "primitive",
        "quote",
        "return",
        "struct",
        "true",
        "try",
        "type",
        "using",
        "where",
        "while",
    }
)


def _julia_ident(key: str, taken: set[str], context: str) -> str:
    """Map a GraphSpec key to a unique Julia identifier (deterministic)."""
    ident = key.replace("-", "_")
    if ident in _JULIA_RESERVED or ident.startswith("_"):
        ident = f"x_{ident}"
    if ident in taken:
        raise ValueError(
            f"emit_rxinfer_jl {context}: keys {key!r} collide on the Julia "
            f"identifier {ident!r} after sanitization"
        )
    taken.add(ident)
    return ident


def _has_undirected_cycle(parent_map: dict[str, tuple[str, ...]]) -> bool:
    """Detect an undirected cycle by joining the components of each edge."""
    root = {key: key for key in parent_map}

    def representative(key: str) -> str:
        while key != root[key]:
            root[key] = root[root[key]]
            key = root[key]
        return key

    for child, parents in parent_map.items():
        for parent in parents:
            left, right = representative(parent), representative(child)
            if left == right:
                return True
            root[right] = left
    return False


def _joint_runner(
    model_name: str, order: tuple[str, ...], parent_map: dict[str, tuple[str, ...]]
) -> list[str]:
    """Emit prior construction, native conditioning, and joint marginalization."""
    axes = {key: axis for axis, key in enumerate(order, start=1)}
    variables = f"{model_name.upper()}_VARS"
    emission_args = ", ".join(
        f"_gnn_emission_{i} = emissions[{i}]" for i in axes.values()
    )
    lines = [
        "function _joint_size(dims)",
        "    n_joint = 1",
        "    for n in dims",
        f'        n_joint <= {_JOINT_STATE_LIMIT} ÷ n || error("Joint state limit exceeded ({_JOINT_STATE_LIMIT})")',
        "        n_joint *= n",
        "    end",
        f'    n_joint <= {_JOINT_EMISSION_LIMIT} ÷ sum(dims) || error("Joint emission entry limit exceeded ({_JOINT_EMISSION_LIMIT})")',
        "    return n_joint",
        "end",
        "",
        f"function _{model_name}_infer_joint(states, tensors, evidence)",
        f"    dims = Tuple(length(states[key]) for key in {variables})",
        "    n_joint = _joint_size(dims)",
        "    # GraphSpec Cartesian order: first axis slowest.",
        "    assignments = CartesianIndices(reverse(dims))",
        f"    cpts = Tuple(tensors[key] for key in {variables})",
        "    observed = [i => findfirst(==(1.0), evidence[key])",
        f"                for (i, key) in enumerate({variables}) if evidence[key] !== missing]",
        "    prior = Vector{Float64}(undef, n_joint)",
        "    supported = falses(n_joint)",
        "    evidence_mass = 0.0",
        "    for (j, assignment) in enumerate(assignments)",
        "        state = reverse(Tuple(assignment))",
        "        # Each CPT is indexed as (child, declared parent 1, parent 2, ...).",
        "        factors = (",
    ]
    for axis, key in enumerate(order, start=1):
        indices = ", ".join(f"state[{axes[k]}]" for k in (key, *parent_map[key]))
        lines.append(f"            cpts[{axis}][{indices}],")
    lines.extend(
        [
            "        )",
            "        # A product rounded to zero is not a structural zero.",
            "        mass = prod(factors)",
            "        if mass < floatmin(Float64) && all(>(0), factors)",
            '            error("Cannot represent positive joint probability at state $j with Float64 precision")',
            "        end",
            "        prior[j] = mass",
            "        # Check support without conditioning or altering the prior.",
            "        if mass > 0.0 && all(pair -> state[first(pair)] == last(pair), observed)",
            "            supported[j] = true",
            "            evidence_mass += mass",
            "        end",
            "    end",
            '    isfinite(evidence_mass) && evidence_mass > 0.0 || error("Evidence has zero or non-finite probability mass")',
            "    total = sum(prior)",
            '    isfinite(total) && total > 0.0 || error("Joint prior has zero or non-finite probability mass")',
            "    prior ./= total",
            "",
            "    # Each column maps its joint state to the observation on that axis.",
            "    emissions = [zeros(Float64, n, n_joint) for n in dims]",
            "    for (j, assignment) in enumerate(assignments)",
            "        state = reverse(Tuple(assignment))",
            "        for i in eachindex(emissions)",
            "            emissions[i][state[i], j] = 1.0",
            "        end",
            "    end",
            "    predict = Dict{Symbol,Any}(Symbol(:e_, k) => KeepLast() for (k, v) in evidence if v === missing)",
            "    data = Dict{Symbol,Any}(Symbol(:e_, k) => v for (k, v) in evidence if v !== missing)",
            f"    result = infer(model = {model_name}(_gnn_prior = prior, {emission_args}),",
            "                   data = data, predictvars = predict, returnvars = Dict(:_gnn_joint => KeepLast()))",
            "    weights = probvec(result.posteriors[:_gnn_joint])",
            "    all(p -> isfinite(p) && p >= 0.0, weights) && isapprox(sum(weights), 1.0) ||",
            '        error("Native joint posterior is not a finite probability distribution")',
            "    # DiscreteTransition floors zero messages. Restore the exact support",
            "    # of deterministic CPTs and observations, not a probability cutoff.",
            "    retained = sum(weights[j] for j in eachindex(weights) if supported[j])",
            '    retained > 0 || error("Native posterior has no mass on the evidence support")',
            "    marginals = [zeros(Float64, n) for n in dims]",
            "    for (j, assignment) in enumerate(assignments)",
            "        supported[j] || continue",
            "        probability = weights[j] / retained",
            "        isapprox(probability, prior[j] / (evidence_mass / total); rtol=1e-9, atol=0) ||",
            '            error("Native inference distorted a positive joint probability at state $j")',
            "        state = reverse(Tuple(assignment))",
            "        for i in eachindex(marginals)",
            "            marginals[i][state[i]] += probability",
            "        end",
            "    end",
            f"    posteriors = Dict(key => Categorical(p) for (key, p) in zip({variables}, marginals))",
            "    predictions = Dict(Symbol(:e_, k) => posteriors[k] for (k, v) in evidence if v === missing)",
            "    return (; posteriors, predictions)",
            "end",
            "",
        ]
    )
    return lines


def emit_rxinfer_jl(spec: GraphSpec, model_name: str = "gnn_bayesnet") -> str:
    """Emit a standalone deterministic RxInfer.jl script for ``spec``.

    Fixed-CPT inference uses one factor per CPT on polytrees and a joint
    categorical factorization for DAGs with undirected cycles. Both use the
    per-variable observation interfaces: observed ``e_<key>`` arguments are
    one-hot data, and unobserved ones are requested via ``predictvars``.
    The separate learning model retains its Dirichlet priors. Marginals are
    printed in topological order and optionally written to a sidecar (``--out``).
    """
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", model_name):
        raise ValueError(
            f"emit_rxinfer_jl: invalid model_name {model_name!r} "
            "(must be a Julia identifier: [A-Za-z_][A-Za-z0-9_]*)"
        )
    order = spec.topological_order()
    states_map = spec._states_map()
    parent_map = {key: spec.parents_of(key) for key in order}
    joint = _has_undirected_cycle(parent_map)
    if joint:
        n_joint = 1
        n_rows = 0
        for states in states_map.values():
            n_joint *= len(states)
            if n_joint > _JOINT_STATE_LIMIT:
                raise ValueError(f"Joint state limit exceeded ({_JOINT_STATE_LIMIT})")
            n_rows += len(states)
        if n_joint * n_rows > _JOINT_EMISSION_LIMIT:
            raise ValueError(
                f"Joint emission entry limit exceeded ({_JOINT_EMISSION_LIMIT})"
            )

    idents: dict[str, str] = {}
    taken: set[str] = set()
    for var in spec.variables:
        idents[var.key] = _julia_ident(var.key, taken, "variable keys")
    raw_parent_keys = any(
        p != idents[p] for parents in parent_map.values() for p in parents
    )

    arg_names = [("A_" if parent_map[k] else "p_") + idents[k] for k in order]
    e_names = [f"e_{idents[key]}" for key in order]
    learn_args = [f"alpha_{arg}" for arg in arg_names]
    occupied = {
        "Categorical",
        "Dirichlet",
        "DirichletCollection",
        "DiscreteTransition",
        "fill",
        "q",
        *arg_names,
        *e_names,
        *learn_args,
        *(f"EYE_{ident}" for ident in idents.values()),
        *(f"uniform_{ident}" for ident in idents.values()),
    }
    # Generated local names start with "_"; no sanitized key can start with it.
    latents = {
        k: f"_gnn_latent_{ident}" if ident in occupied else ident
        for k, ident in idents.items()
    }

    lines: list[str] = []
    lines.append("#!/usr/bin/env julia")
    lines.append(
        "# RxInfer.jl Bayes-net inference — generated by gnn.rxinfer_bridge (GNN)."
    )
    lines.append(
        "# GraphSpec format: dafjev.bayesnet/1 (pinned cross-repo contract with daf-jev)."
    )
    lines.append("#")
    lines.append(
        "# Jev integration points (upstream / within / downstream; full story in"
    )
    lines.append("# the module docstring of src/gnn/rxinfer_bridge.py and")
    lines.append("# examples/rxinfer/README.md):")
    lines.append("#   upstream   — CPTs and structure produced by daf-jev elicitation")
    lines.append(
        "#                (propose_structure + elicit_cpts), exchanged as this"
    )
    lines.append("#                GraphSpec JSON")
    lines.append(
        '#   within     — RESERVED: the optional GraphSpec "jev_factors" field'
    )
    lines.append(
        "#                carries Jev-derived factors for future use; this script"
    )
    lines.append(
        f"#                ignores it ({'present' if spec.jev_factors else 'absent'} in this input)"
    )
    lines.append("#   downstream — posteriors printed below; --out FILE writes a")
    lines.append("#                posteriors sidecar JSON for re-asking daf-jev")
    lines.append("#                (see examples/rxinfer/README.md)")
    lines.append("#")
    lines.append("# Usage:")
    lines.append(
        "#   julia --project=. <script>.jl <graphspec.json> [--evidence key=state ...] [--out FILE] [--learn]"
    )
    lines.append("#")
    lines.append(
        "# Deterministic: identical GraphSpec input produces identical script text."
    )
    lines.append("")
    lines.append("using RxInfer")
    lines.append("using JSON")
    lines.append("")
    vars_list = ", ".join(f":{idents[key]}" for key in order)
    lines.append(f"const {model_name.upper()}_VARS = [{vars_list}]")
    lines.append(
        f"const {model_name.upper()}_VARS_SET = Set({model_name.upper()}_VARS)"
    )
    lines.append("const CHILD_PARENTS = Dict{Symbol,Vector{Symbol}}(")
    for key in order:
        parents = ", ".join(f":{idents[p]}" for p in parent_map[key])
        lines.append(f"    :{idents[key]} => Symbol[{parents}],")
    lines.append(")")
    for key in order:
        n_states = len(states_map[key])
        lines.append(
            f"const EYE_{idents[key]} = "
            f"[Float64(i == j) for i in 1:{n_states}, j in 1:{n_states}]"
        )
    raw_to_ident = ", ".join(
        f":{raw} => :{ident}" if raw == ident else f'Symbol("{raw}") => :{ident}'
        for raw, ident in sorted(idents.items())
    )
    lines.append(f"const RAW_TO_IDENT = Dict{{Symbol,Symbol}}({raw_to_ident})")
    lines.append(
        "const IDENT_TO_RAW = Dict{Symbol,Symbol}(v => k for (k, v) in RAW_TO_IDENT)"
    )
    lines.append("const LEARNING_ITERATIONS = 25")
    lines.append("const LEARNING_PRIOR_SCALE = 10.0")
    lines.append("const LEARNING_ALPHA_EPS = 1e-6")
    lines.append("")

    lines.append('"""')
    lines.append("    load_spec(path) -> (spec, states, tensors)")
    lines.append("")
    lines.append(
        "Load and validate a dafjev.bayesnet/1 GraphSpec JSON; return the parsed"
    )
    lines.append("spec, the states map (Symbol key -> vector of state labels), and the")
    lines.append(
        "CPT tensors (Symbol child -> Array{Float64} with dims (child, p1, p2, ...))."
    )
    lines.append('"""')
    lines.append("function load_spec(path::AbstractString)")
    lines.append('    isfile(path) || error("GraphSpec file not found: $path")')
    lines.append("    spec = JSON.parsefile(path)")
    lines.append('    got = get(spec, "format", nothing)')
    lines.append(
        '    got == "dafjev.bayesnet/1" || error("GraphSpec format: expected \\"dafjev.bayesnet/1\\", got $got")'
    )
    lines.append("    states = Dict{Symbol,Vector{String}}()")
    lines.append('    for var in get(spec, "variables", [])')
    lines.append('        raw_key = Symbol(String(var["key"]))')
    lines.append(
        '        haskey(RAW_TO_IDENT, raw_key) || error("GraphSpec variables: unknown key $raw_key (not in the compiled model)")'
    )
    lines.append("        key = RAW_TO_IDENT[raw_key]")
    lines.append(
        '        haskey(states, key) && error("GraphSpec variables: duplicate key $key")'
    )
    lines.append('        sts = String.(var["states"])')
    lines.append(
        '        length(sts) >= 2 || error("GraphSpec variable $key: needs at least 2 states")'
    )
    lines.append("        states[key] = sts")
    lines.append("    end")
    lines.append("    for key in " + model_name.upper() + "_VARS")
    lines.append(
        '        haskey(states, key) || error("GraphSpec variables: model variable $key missing")'
    )
    lines.append("    end")
    lines.append("    for key in sort!(collect(keys(states)); by=String)")
    lines.append(
        "        key in "
        + model_name.upper()
        + '_VARS_SET || error("GraphSpec variables: unknown key $key not in the compiled model")'
    )
    lines.append("    end")
    lines.append('    cpts = get(spec, "cpts", nothing)')
    lines.append(
        '    cpts isa AbstractDict || error("GraphSpec cpts: must be an object keyed by child")'
    )
    if joint:
        lines.append("    _joint_size(map(length, values(states)))")
    lines.append("    tensors = Dict{Symbol,Any}()")
    lines.append("    for child in " + model_name.upper() + "_VARS")
    lines.append("        parents = CHILD_PARENTS[child]")
    lines.append("        cpt = get(cpts, String(IDENT_TO_RAW[child]), nothing)")
    lines.append(
        '        cpt === nothing && error("GraphSpec cpts: missing CPT for $child")'
    )
    lines.append('        declared = Symbol.(String.(get(cpt, "parents", [])))')
    if raw_parent_keys:
        lines.append("        raw_parents = [IDENT_TO_RAW[p] for p in parents]")
        lines.append(
            '        declared == raw_parents || error("GraphSpec cpts[$child]: parents must be $(raw_parents), got $(declared)")'
        )
    else:
        lines.append(
            '        Tuple(declared) == Tuple(parents) || error("GraphSpec cpts[$child]: parents must be $(parents), got $(declared)")'
        )
    lines.append('        rows = get(cpt, "rows", nothing)')
    lines.append(
        '        rows isa AbstractVector || error("GraphSpec cpts[$child]: rows must be a list")'
    )
    lines.append("        n_child = length(states[child])")
    lines.append("        if isempty(parents)")
    lines.append(
        '            length(rows) == 1 || error("GraphSpec cpts[$child]: expected exactly 1 prior row")'
    )
    lines.append('            probs = Float64.(rows[1]["probabilities"])')
    lines.append(
        '            length(probs) == n_child || error("GraphSpec cpts[$child]: prior row must have $n_child probabilities")'
    )
    lines.append("            _check_row(child, probs)")
    lines.append("            tensors[child] = probs")
    lines.append("        else")
    lines.append("            expected_rows = prod(length(states[p]) for p in parents)")
    lines.append(
        '            length(rows) == expected_rows || error("GraphSpec cpts[$child]: expected $expected_rows rows, got $(length(rows))")'
    )
    lines.append(
        "            dims = vcat([n_child], [length(states[p]) for p in parents])"
    )
    lines.append("            T = zeros(Float64, dims...)")
    lines.append("            for row in rows")
    lines.append('                assignment = get(row, "assignment", nothing)')
    lines.append(
        '                assignment isa AbstractDict || error("GraphSpec cpts[$child]: row assignment must be an object")'
    )
    lines.append("                idx = Int[]")
    lines.append("                for p in parents")
    parent_key = "IDENT_TO_RAW[p]" if raw_parent_keys else "p"
    lines.append(
        f"                    label = String(assignment[String({parent_key})])"
    )
    lines.append("                    i = findfirst(==(label), states[p])")
    lines.append(
        '                    i === nothing && error("GraphSpec cpts[$child]: unknown state $label for parent $p")'
    )
    lines.append("                    push!(idx, i)")
    lines.append("                end")
    lines.append('                probs = Float64.(row["probabilities"])')
    lines.append(
        '                length(probs) == n_child || error("GraphSpec cpts[$child]: row must have $n_child probabilities")'
    )
    lines.append("                _check_row(child, probs)")
    lines.append("                T[:, idx...] = probs")
    lines.append("            end")
    lines.append("            tensors[child] = T")
    lines.append("        end")
    lines.append("    end")
    lines.append("    return spec, states, tensors")
    lines.append("end")
    lines.append("")
    lines.append("function _check_row(child::Symbol, probs::AbstractVector{Float64})")
    lines.append("    for p in probs")
    lines.append(
        '        isfinite(p) && p >= 0.0 || error("GraphSpec cpts[$child]: probability $p is not finite and non-negative")'
    )
    lines.append("    end")
    lines.append(
        '    abs(sum(probs) - 1.0) <= 1e-6 || error("GraphSpec cpts[$child]: probabilities sum to $(sum(probs)), expected 1.0 within 1e-6")'
    )
    lines.append("    return nothing")
    lines.append("end")
    lines.append("")

    # --- main @model -----------------------------------------------------
    if joint:
        emission_names = [f"_gnn_emission_{i}" for i in range(1, len(order) + 1)]
        joint_args = ", ".join(["_gnn_prior", *emission_names, *e_names])
        lines.append("# Exact fixed-CPT inference for a DAG with undirected cycles.")
        lines.append(f"@model function {model_name}({joint_args})")
        lines.append("    _gnn_joint ~ Categorical(_gnn_prior)")
        for e_name, emission in zip(e_names, emission_names):
            lines.append(f"    {e_name} ~ DiscreteTransition(_gnn_joint, {emission})")
    else:
        lines.append(
            "@model function " + model_name + "(" + ", ".join(arg_names + e_names) + ")"
        )
        for key in order:
            cpt_parents = parent_map[key]
            if cpt_parents:
                t_args = ", ".join(
                    [latents[cpt_parents[0]], f"A_{idents[key]}"]
                    + [latents[p] for p in cpt_parents[1:]]
                )
                lines.append(f"    {latents[key]} ~ DiscreteTransition({t_args})")
            else:
                lines.append(f"    {latents[key]} ~ Categorical(p_{idents[key]})")
        for key in order:
            lines.append(
                f"    e_{idents[key]} ~ DiscreteTransition({latents[key]}, EYE_{idents[key]})"
            )
    lines.append("end")
    lines.append("")

    # --- learning variant (Dirichlet priors) ------------------------------
    parented = [key for key in order if parent_map[key]]
    lines.append("# --- Learning variant (Dirichlet priors for CPT learning) ---")
    lines.append(
        "# Replace fixed data-arg probabilities with latent Dirichlet priors so"
    )
    lines.append(
        "# RxInfer can learn the CPTs from evidence (pass --learn). Priors use a"
    )
    lines.append(
        "# plain Dirichlet; parented CPTs use DirichletCollection (independent"
    )
    lines.append(
        "# Dirichlets along the FIRST dimension, matching A[child, p1, p2, ...])."
    )
    lines.append(
        "@model function "
        + model_name
        + "_learning("
        + ", ".join(learn_args + e_names)
        + ")"
    )
    for key in order:
        if parent_map[key]:
            cpt_parents = parent_map[key]
            t_args = ", ".join(
                [latents[cpt_parents[0]], f"A_{idents[key]}"]
                + [latents[p] for p in cpt_parents[1:]]
            )
            lines.append(
                f"    A_{idents[key]} ~ DirichletCollection(alpha_A_{idents[key]})"
            )
            lines.append(f"    {latents[key]} ~ DiscreteTransition({t_args})")
        else:
            lines.append(f"    p_{idents[key]} ~ Dirichlet(alpha_p_{idents[key]})")
            lines.append(f"    {latents[key]} ~ Categorical(p_{idents[key]})")
    for key in order:
        lines.append(
            f"    e_{idents[key]} ~ DiscreteTransition({latents[key]}, EYE_{idents[key]})"
        )
    lines.append("end")
    lines.append("")
    # Even a graph of independent roots has a mean-field feedback loop
    # between each latent Dirichlet prior and its categorical variable.
    init_args = [f"alpha_A_{idents[key]}" for key in parented]
    init_args.extend(f"uniform_{idents[key]}" for key in order)
    lines.append(
        f"@initialization function {model_name}_learning_init({', '.join(init_args)})"
    )
    for key in parented:
        lines.append(
            f"    q(A_{idents[key]}) = DirichletCollection(alpha_A_{idents[key]})"
        )
    for key in order:
        lines.append(f"    q({latents[key]}) = Categorical(uniform_{idents[key]})")
    lines.append("end")
    lines.append("")

    if joint:
        lines.extend(_joint_runner(model_name, order, parent_map))
    # --- args, evidence, main --------------------------------------------
    lines.append("function parse_args(argv::Vector{String})")
    lines.append(
        '    isempty(argv) && error("usage: julia <script>.jl <graphspec.json> [--evidence key=state ...] [--out FILE] [--learn]")'
    )
    lines.append("    spec_path = argv[1]")
    lines.append("    evidence_labels = Dict{Symbol,String}()")
    lines.append("    out_path = nothing")
    lines.append("    learn = false")
    lines.append("    i = 2")
    lines.append("    while i <= length(argv)")
    lines.append("        arg = argv[i]")
    lines.append('        if arg == "--evidence"')
    lines.append(
        '            i + 1 <= length(argv) || error("--evidence requires a key=state value")'
    )
    lines.append('            kv = split(argv[i+1], "="; limit=2)')
    lines.append(
        '            length(kv) == 2 || error("--evidence expects key=state, got $(argv[i+1])")'
    )
    lines.append("            key = Symbol(strip(kv[1]))")
    lines.append(
        '            haskey(evidence_labels, key) && error("duplicate evidence key: $key")'
    )
    lines.append("            evidence_labels[key] = String(strip(kv[2]))")
    lines.append("            i += 2")
    lines.append('        elseif arg == "--out"')
    lines.append('            i + 1 <= length(argv) || error("--out requires a path")')
    lines.append("            out_path = argv[i+1]")
    lines.append("            i += 2")
    lines.append('        elseif arg == "--learn"')
    lines.append("            learn = true")
    lines.append("            i += 1")
    lines.append("        else")
    lines.append('            error("unknown argument: $arg")')
    lines.append("        end")
    lines.append("    end")
    lines.append("    return spec_path, evidence_labels, out_path, learn")
    lines.append("end")
    lines.append("")
    lines.append("function resolve_evidence(evidence_labels, states)")
    lines.append("    evidence = Dict{Symbol,Any}()")
    lines.append("    for ident in " + model_name.upper() + "_VARS")
    lines.append("        evidence[ident] = missing")
    lines.append("    end")
    lines.append(
        "    for (key, label) in sort!(collect(evidence_labels); by=x->String(x[1]))"
    )
    lines.append(
        '        haskey(RAW_TO_IDENT, key) || error("evidence key not in model: $key")'
    )
    lines.append("        ident = RAW_TO_IDENT[key]")
    lines.append("        options = get(states, ident, nothing)")
    lines.append(
        '        options === nothing && error("evidence key not in model: $key")'
    )
    lines.append("        idx = findfirst(==(label), options)")
    lines.append(
        '        idx === nothing && error("evidence state not in states of $key: $label (states: $options)")'
    )
    lines.append("        onehot = zeros(Float64, length(options))")
    lines.append("        onehot[idx] = 1.0")
    lines.append("        evidence[ident] = onehot")
    lines.append("    end")
    lines.append("    return evidence")
    lines.append("end")
    lines.append("")
    lines.append("function main(argv::Vector{String})")
    lines.append("    spec_path, evidence_labels, out_path, learn = parse_args(argv)")
    lines.append("    spec, states, tensors = load_spec(spec_path)")
    lines.append("    evidence = resolve_evidence(evidence_labels, states)")
    if spec.jev_factors:
        lines.append(
            f"    # jev_factors present in this GraphSpec (RESERVED 'within' "
            f"field): {len(spec.jev_factors)} entries; ignored by this script."
        )
    lines.append("    if learn")
    lines.append("        result = _run_learning(states, tensors, evidence)")
    lines.append("    else")
    lines.append("        result = _run_inference(states, tensors, evidence)")
    lines.append("    end")
    lines.append("    if out_path !== nothing")
    lines.append("        _write_sidecar(result, states, evidence, out_path)")
    lines.append("    end")
    lines.append("    return 0")
    lines.append("end")
    lines.append("")

    latent_returns = (
        ", ".join(
            f":{k} => result.posteriors[:{latents[key]}]" for key, k in idents.items()
        )
        if latents != idents
        else None
    )
    lines.append("function _run_inference(states, tensors, evidence::Dict{Symbol,Any})")
    if joint:
        lines.append(
            f"    result = _{model_name}_infer_joint(states, tensors, evidence)"
        )
    else:
        model_kwargs = ", ".join(
            f"{arg} = tensors[:{idents[key]}]" for arg, key in zip(arg_names, order)
        )
        # Seeding the observed interfaces can mask child-to-parent messages.
        # A polytree has no loop to break: let RxInfer schedule exact messages.
        lines.append(
            f"    result = infer(model = {model_name}({model_kwargs}), "
            "data = Dict{Symbol,Any}(Symbol(:e_, k) => v for (k, v) in evidence), "
            "returnvars = KeepLast())"
        )
        if latent_returns is not None:
            lines.append(
                f"    result = (posteriors = Dict({latent_returns}), predictions = result.predictions)"
            )
    lines.append('    println("Observed evidence:")')
    lines.append("    for key in " + model_name.upper() + "_VARS")
    lines.append("        evidence[key] === missing && continue")
    lines.append(
        '        println("  $(IDENT_TO_RAW[key]) = $(states[key][findfirst(==(1.0), evidence[key])])")'
    )
    lines.append("    end")
    lines.append('    println("Posteriors (marginal P(key)):")')
    lines.append("    for key in " + model_name.upper() + "_VARS")
    lines.append("        evidence[key] !== missing && continue")
    lines.append("        probs = probvec(result.posteriors[key])")
    lines.append(
        '        rendered = join(["$(states[key][i])=$(round(probs[i]; digits=6))" for i in 1:length(probs)], "  ")'
    )
    lines.append('        println("  $(IDENT_TO_RAW[key]): $(rendered)")')
    lines.append("    end")
    lines.append("    return result")
    lines.append("end")
    lines.append("")

    lines.append("function _run_learning(states, tensors, evidence::Dict{Symbol,Any})")
    lines.append("    alphas = Dict{Symbol,Any}()")
    lines.append("    for key in " + model_name.upper() + "_VARS")
    lines.append(
        "        alphas[key] = tensors[key] .* LEARNING_PRIOR_SCALE .+ LEARNING_ALPHA_EPS"
    )
    lines.append("    end")
    learn_kwargs = ", ".join(
        f"{arg} = alphas[:{idents[key]}]" for arg, key in zip(learn_args, order)
    )
    learn_init_args = ", ".join(
        [f"alphas[:{idents[key]}]" for key in parented]
        + [
            f"fill(1.0 / length(states[:{idents[key]}]), "
            f"length(states[:{idents[key]}]))"
            for key in order
        ]
    )
    lines.append("    # RxInfer cannot score Bethe free energy during prediction.")
    lines.append("    complete = !any(ismissing, values(evidence))")
    lines.append(
        f"    result = infer(model = {model_name}_learning({learn_kwargs}), "
        "data = Dict{Symbol,Any}(Symbol(:e_, k) => v for (k, v) in evidence), "
        f"constraints = MeanField(), initialization = {model_name}_learning_init({learn_init_args}), "
        "returnvars = KeepLast(), "
        "iterations = LEARNING_ITERATIONS, free_energy = complete)"
    )
    lines.append(
        '    println("Learning inference completed (iterations = $(LEARNING_ITERATIONS)).")'
    )
    lines.append(
        '    complete && println("Final variational free energy: $(last(result.free_energy))")'
    )
    if latent_returns is not None:
        lines.append(
            f"    return (posteriors = Dict({latent_returns}), free_energy = complete ? result.free_energy : nothing)"
        )
    else:
        lines.append("    return result")
    lines.append("end")
    lines.append("")

    lines.append(
        "function _write_sidecar(result, states, evidence::Dict{Symbol,Any}, out_path::AbstractString)"
    )
    lines.append("    doc = Dict{String,Any}()")
    lines.append('    doc["format"] = "dafjev.bayesnet-posteriors/1"')
    lines.append(
        '    doc["evidence"] = Dict(String(IDENT_TO_RAW[k]) => String(states[k][findfirst(==(1.0), v)]) for (k, v) in evidence if v !== missing)'
    )
    lines.append('    doc["posteriors"] = Dict{String,Any}()')
    lines.append("    for key in " + model_name.upper() + "_VARS")
    lines.append(
        "        probs = evidence[key] === missing ? probvec(result.posteriors[key]) : evidence[key]"
    )
    lines.append(
        '        doc["posteriors"][String(IDENT_TO_RAW[key])] = Dict(label => p for (label, p) in zip(states[key], probs))'
    )
    lines.append("    end")
    lines.append('    open(out_path, "w") do io')
    lines.append("        JSON.print(io, doc, 2)")
    lines.append("    end")
    lines.append('    println("Wrote posteriors sidecar: $out_path")')
    lines.append("    return nothing")
    lines.append("end")
    lines.append("")
    lines.append("if abspath(PROGRAM_FILE) == @__FILE__")
    lines.append("    exit(main(ARGS))")
    lines.append("end")
    lines.append("")
    return "\n".join(lines)
