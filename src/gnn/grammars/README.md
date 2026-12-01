# GNN Grammars

This directory contains formal grammar specifications for the GNN language:

- `bnf.bnf` - Backus-Naur Form grammar
- `ebnf.ebnf` - Extended Backus-Naur Form grammar

These grammars define the syntax rules for parsing GNN model files.

## Unicode Character Support

Both grammar specifications have been updated to handle Unicode characters, especially the Greek letter π (pi) used in Active Inference policy variables. This ensures proper parsing of the reference actinf_pomdp_agent.md model.

## Comment Handling

Single hashtag comments (e.g., `# comment`) are now properly recognized in both grammars, matching the format used in the reference model.

## Extension Sections

Both grammars accept extension sections after any section. The
`extension_section` production (`<extension_section>` in BNF) names either a
section registered in `gnn.schemas.extension_registry` or a private
`X-<Owner>-<Name>` section; readers keep the body verbatim. See
[extension sections](../../../docs/gnn/reference/gnn_syntax.md#extension-sections).

## Active Inference Support

Special handling for Active Inference specific variables (A, B, C, D, E, G, π) has been added to ensure compatibility with standard Active Inference POMDP models. The grammars now explicitly recognize these variables and their roles in the model.
