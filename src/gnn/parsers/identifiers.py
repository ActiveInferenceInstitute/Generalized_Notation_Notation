"""Target-language identifiers for GNN names.

A GNN name may contain Unicode letters such as ``π``, digits, ``_`` and the
prime ``'``. Target languages are stricter: TLA+, Alloy, Isabelle, Maxima and
Z identifiers are ASCII here, Haskell type names start with an uppercase
letter, most languages reject the prime, and every language reserves words
(``in``, ``type``, ``data``, ``sig`` ...) that are valid GNN names.

:func:`identifier_map` maps a set of GNN names to identifiers of one target
language: valid, unreserved and pairwise distinct. A name that is already a
valid identifier keeps its spelling. Any other name is transliterated (Greek
letters by name, ``π`` -> ``pi``; the prime -> ``_prime``), given the required
initial case, suffixed with ``_`` when it is a reserved word and numbered
(``_2``, ``_3`` ...) when the spelling is taken. Names are processed in sorted
order, so the result does not depend on declaration order.

Serializers record each changed spelling in the embedded ``MODEL_DATA``
under :data:`IDENTIFIER_MAP_KEY` (emitted identifier -> GNN name), and readers
apply it with :func:`restore_identifiers`, so a model read back carries the
original names.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterable, Literal, Mapping, Optional

if TYPE_CHECKING:
    from .common import GNNInternalRepresentation

#: ``MODEL_DATA`` key holding the emitted identifier -> GNN name mapping.
IDENTIFIER_MAP_KEY = "identifier_map"

_GREEK: Dict[str, str] = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "ι": "iota",
    "κ": "kappa",
    "λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "ξ": "xi",
    "ο": "omicron",
    "π": "pi",
    "ρ": "rho",
    "σ": "sigma",
    "ς": "sigma",
    "τ": "tau",
    "υ": "upsilon",
    "φ": "phi",
    "χ": "chi",
    "ψ": "psi",
    "ω": "omega",
}
_GREEK.update(
    {
        lower.upper(): name.capitalize()
        for lower, name in _GREEK.items()
        if lower.upper() != lower
    }
)


@dataclass(frozen=True)
class IdentifierRule:
    """The identifier syntax and reserved words of one target language."""

    language: str
    #: Full-match pattern of a valid identifier.
    pattern: re.Pattern[str]
    #: Keywords and names the emitted file already defines or imports.
    reserved: frozenset[str]
    #: Transliterate non-ASCII letters (``π`` -> ``pi``).
    ascii_only: bool = True
    #: The prime ``'`` may appear in an identifier.
    prime: bool = False
    #: Required case of the first letter.
    initial: Optional[Literal["upper", "lower"]] = None

    def has_syntax(self, name: str) -> bool:
        """Return True when ``name`` matches the pattern and the initial case."""
        if not self.pattern.fullmatch(name):
            return False
        if self.initial == "upper":
            return name[0].isupper()
        if self.initial == "lower":
            return name[0].islower()
        return True

    def is_valid(self, name: str) -> bool:
        """Return True when ``name`` is a valid, unreserved identifier."""
        return self.has_syntax(name) and name not in self.reserved


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


_ASCII = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_ASCII_PRIME = re.compile(r"[A-Za-z][A-Za-z0-9_']*")
_UNICODE_PRIME = re.compile(r"[^\W\d_][\w']*")

#: Identifier rules keyed by ``GNNFormat.value`` plus the Haskell function
#: rule ``haskell_function`` and the Protobuf package rule.
IDENTIFIER_RULES: Dict[str, IdentifierRule] = {
    "tla_plus": IdentifierRule(
        "TLA+",
        re.compile(r"(?!WF_|SF_)[A-Za-z][A-Za-z0-9_]*"),
        _words(
            "ACTION ASSUME ASSUMPTION AXIOM BOOLEAN BY CASE CHOOSE CONSTANT"
            " CONSTANTS COROLLARY DEF DEFINE DEFS DOMAIN ELSE ENABLED EXCEPT"
            " EXTENDS FALSE HAVE HIDE IF IN INSTANCE LAMBDA LEMMA LET LOCAL"
            " MODULE NEW OBVIOUS OMITTED ONLY OTHER PICK PROOF PROPOSITION"
            " PROVE QED RECURSIVE STATE STRING SUBSET SUFFICES TAKE TEMPORAL"
            " THEN THEOREM TRUE UNCHANGED UNION USE VARIABLE VARIABLES WITH"
            " WITNESS Int Nat Real Infinity Seq TypeOK"
        ),
    ),
    "coq": IdentifierRule(
        "Coq",
        re.compile(r"[^\W\d][\w']*"),
        _words(
            "_ Axiom CoFixpoint Definition End Fixpoint Hypothesis IF Import"
            " Module Parameter Prop Require SProp Set Theorem Type Variable as"
            " at cofix else end exists exists2 fix for forall fun if in let"
            " match return then using where with Fin R Z bool list nat string"
        ),
        ascii_only=False,
        prime=True,
    ),
    "alloy": IdentifierRule(
        "Alloy",
        _ASCII,
        _words(
            "abstract after all always and as assert before but check disj"
            " else enum eventually exactly expect extends fact for fun"
            " historically iden iff implies in Int int let lone module no none"
            " not once one open or part pred private releases run seq set sig"
            " since some steps String sum this triggered univ until var"
            " Connections Parameters dimensions value"
        ),
    ),
    "z_notation": IdentifierRule(
        "Z",
        _ASCII,
        _words("else false if let parents pre section then true"),
    ),
    "scala": IdentifierRule(
        "Scala",
        re.compile(r"[^\W\d]\w*"),
        _words(
            "_ abstract case catch class def do else enum export extends false"
            " final finally for forSome given if implicit import lazy macro"
            " match new null object override package private protected return"
            " sealed super then this throw trait true try type val var while"
            " with yield Any Boolean Double List identity"
        ),
        ascii_only=False,
    ),
    "haskell": IdentifierRule(
        "Haskell",
        re.compile(r"[^\W\d_][\w']*"),
        _words("Bool Double Int String"),
        ascii_only=False,
        prime=True,
        initial="upper",
    ),
    "haskell_function": IdentifierRule(
        "Haskell",
        re.compile(r"[^\W\d_][\w']*"),
        _words(
            "_ case class data default deriving do else foreign if import in"
            " infix infixl infixr instance let module newtype of then type"
            " where sort undefined"
        ),
        ascii_only=False,
        prime=True,
        initial="lower",
    ),
    "agda": IdentifierRule(
        "Agda",
        _UNICODE_PRIME,
        _words(
            "abstract codata coinductive constructor data do eta-equality"
            " field forall hiding import in inductive infix infixl infixr"
            " instance interleaved let macro module mutual no-eta-equality"
            " opaque open overlap pattern postulate primitive private public"
            " quote quoteTerm record renaming rewrite syntax tactic to"
            " unfolding unquote unquoteDecl unquoteDef using variable where"
            " with Prop Set Setω Bool Level List String lift lower suc zero"
            " ℕ ℝ ℤ λ ∀"
        ),
        ascii_only=False,
        prime=True,
    ),
    "isabelle": IdentifierRule(
        "Isabelle",
        _ASCII_PRIME,
        _words(
            "and begin bool by case datatype definition else end fixes for fun"
            " if imports in int is lemma let list nat of real set shows string"
            " text then theorem theory type_synonym typedecl where"
        ),
        prime=True,
    ),
    "maxima": IdentifierRule(
        "Maxima",
        _ASCII,
        _words(
            "and do else elseif false for from if in ind inf infinity minf"
            " next not or step then thru true und unless while zeroa zerob"
            " matrix"
        ),
    ),
    "xsd": IdentifierRule(
        "XML Schema",
        re.compile(r"(?![Xx][Mm][Ll])[^\W\d][\w.\-]*"),
        frozenset(),
        ascii_only=False,
    ),
    "protobuf_package": IdentifierRule(
        "Protocol Buffers",
        re.compile(r"[a-z_][a-z0-9_]*"),
        _words(
            "bool bytes double enum extend extensions false fixed32 fixed64"
            " float import int32 int64 map max message oneof option optional"
            " package public repeated required reserved returns rpc service"
            " sfixed32 sfixed64 sint32 sint64 stream string syntax to true"
            " uint32 uint64 weak"
        ),
        initial="lower",
    ),
}


def _transliterate(name: str, rule: IdentifierRule) -> str:
    parts: list[str] = []
    for char in name:
        if char == "'" and not rule.prime:
            parts.append("_prime")
        elif char == "_" or char == "'" or (char.isascii() and char.isalnum()):
            parts.append(char)
        elif not rule.ascii_only and char.isalnum():
            parts.append(char)
        elif char in _GREEK:
            parts.append(_GREEK[char])
        else:
            ascii_form = (
                unicodedata.normalize("NFKD", char)
                .encode("ascii", "ignore")
                .decode("ascii")
            )
            parts.append(ascii_form if ascii_form.isalnum() else f"u{ord(char):04x}")
    return "".join(parts)


def _with_initial(text: str, rule: IdentifierRule) -> str:
    if not text or not (text[0].isalpha() and text[0] != "_"):
        text = "v" + text
    if rule.initial == "upper":
        return text[0].upper() + text[1:]
    if rule.initial == "lower":
        return text[0].lower() + text[1:]
    return text


def mangle_identifier(name: str, rule: IdentifierRule) -> str:
    """Return one candidate identifier for ``name`` (without collision checks).

    Raises:
        ValueError: No identifier of the rule's syntax can be formed.
    """
    if rule.is_valid(name):
        return name
    candidate = _with_initial(_transliterate(name, rule), rule)
    # A caseless first letter cannot start a Haskell type name, and
    # "xml..." cannot start an XML name: a "v" prefix fixes both.
    for fallback in (
        lambda text: "v" + text,
        lambda text: re.sub(r"[^A-Za-z0-9_]", "_", text),
        lambda text: re.sub(r"[^a-z0-9_]", "_", text.lower()),
    ):
        if rule.has_syntax(candidate):
            break
        candidate = _with_initial(fallback(candidate), rule)
    if candidate in rule.reserved:
        candidate += "_"
    if not rule.is_valid(candidate):
        raise ValueError(f"cannot form a {rule.language} identifier from {name!r}")
    return candidate


def identifier_map(
    names: Iterable[str], rule: IdentifierRule, *, taken: Iterable[str] = ()
) -> Dict[str, str]:
    """Map each GNN name to a distinct valid identifier of ``rule``'s language.

    Args:
        names: GNN names that share one namespace in the emitted file.
        rule: The target language's identifier rule.
        taken: Further identifiers the emitted file defines (module name ...).

    Returns:
        GNN name -> emitted identifier, for every name in ``names``.
    """
    unique = sorted(set(names))
    used = set(taken)
    emitted: Dict[str, str] = {}
    for name in unique:
        if rule.is_valid(name) and name not in used:
            emitted[name] = name
            used.add(name)
    for name in unique:
        if name in emitted:
            continue
        base = mangle_identifier(name, rule)
        candidate, number = base, 2
        while candidate in used or not rule.is_valid(candidate):
            if number > len(unique) + len(used) + 2:
                raise ValueError(f"no free {rule.language} identifier for {name!r}")
            candidate, number = f"{base}_{number}", number + 1
        emitted[name] = candidate
        used.add(candidate)
    return emitted


def module_identifier(
    model_name: str, rule: IdentifierRule, *, suffix: str = ""
) -> str:
    """Return a valid top-level name (module, theory, package) for a model.

    Spaces and hyphens are dropped first, as the serializers always did, so
    an ordinary title keeps its existing module name.
    """
    compact = model_name.replace(" ", "").replace("-", "") or "GNNModel"
    return identifier_map([compact + suffix], rule)[compact + suffix]


def model_names(
    model: GNNInternalRepresentation, *, parameters: bool = False
) -> list[str]:
    """Return the variable and connection-endpoint names of ``model``.

    ``parameters`` adds parameter names, for targets where parameters and
    variables share one namespace.
    """
    names = [variable.name for variable in model.variables]
    for connection in model.connections:
        names.extend(connection.source_variables)
        names.extend(connection.target_variables)
    if parameters:
        names.extend(parameter.name for parameter in model.parameters)
    return names


def reverse_identifier_map(emitted: Mapping[str, str]) -> Dict[str, str]:
    """Return the ``MODEL_DATA`` form: emitted identifier -> changed GNN name."""
    return {
        identifier: name for name, identifier in emitted.items() if identifier != name
    }


def restore_identifiers(
    model: GNNInternalRepresentation, embedded_data: Mapping[str, Any]
) -> None:
    """Rename emitted identifiers in ``model`` back to their GNN names.

    Emitted spellings never coincide with a GNN name of the same model, so a
    model already holding the original names is unchanged.
    """
    mapping = embedded_data.get(IDENTIFIER_MAP_KEY)
    if not isinstance(mapping, dict) or not mapping:
        return

    def restore(name: str) -> str:
        original = mapping.get(name, name)
        return original if isinstance(original, str) else name

    for variable in model.variables:
        variable.name = restore(variable.name)
    for connection in model.connections:
        connection.source_variables = [
            restore(name) for name in connection.source_variables
        ]
        connection.target_variables = [
            restore(name) for name in connection.target_variables
        ]
    for parameter in model.parameters:
        parameter.name = restore(parameter.name)
    for ontology in model.ontology_mappings:
        ontology.variable_name = restore(ontology.variable_name)
