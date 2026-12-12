# gnn.types

Shared dataclass types for the GNN pipeline: the parsed-document model
(`ParsedGNN`, `GNNVariable`, `GNNConnection`), validation and round-trip
results, and the syntax types `GNNFormat`, `GNNInternalRepresentation` and
`ParseResult`. These types can be used without loading the parser registry.
The existing imports from `gnn.parsers.common` and serialized class names
continue to refer to those same types.

```python
from gnn.types import ParsedGNN, ValidationLevel
```

Importing `gnn.types` is stdlib-light; see `AGENTS.md` for the module
contract and `definitions.py` and `syntax.py` for the definitions.
