#!/usr/bin/env python3
"""
Parameter and continuous-collection parsing for the POMDP extractor.

Mechanical extraction from ``gnn.extract.pomdp_extractor`` (M-01 band split):
``POMDPParametersMixin`` holds the verbatim parameter-parsing machinery —
model-kind detection, continuous dimension extraction, per-factor continuous
parameter collection, matrix provenance, variable descriptions, initial
parameterization, and the literal value parsers. Numeric braced values are
read by ``gnn.schemas.matrix_literal.parse_matrix_literal`` against their
declaration; that import and the lazy ``gnn.utils.runtime_safety.safe_eval``
import stay inside the methods.

This module is stdlib-only at import time.
"""

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, cast

from .pomdp_support import POMDPExtractorSupportMixin

if TYPE_CHECKING:
    import logging


#: ``name = {`` starts a braced value (spaces around ``=`` allowed).
_BRACED_ASSIGNMENT = re.compile(r"^(?P<name>[^=#{]+?)\s*=\s*(?P<value>\{.*)$")
#: ``name[dims...]`` declaration at the start of a StateSpaceBlock line.
_DECLARATION = re.compile(
    r"^(?P<name>[A-Za-z_\u03c0][A-Za-z0-9_\u03c0']*)\[(?P<dims>[^\]]*)\]"
)


def _close_braces(code: str, depth: int) -> Tuple[int, Optional[int]]:
    """Scan one line of a braced value from nesting ``depth``.

    Returns the depth after the line and, when the value's closing brace is on
    this line, the index just past it (text after it is not part of the value).
    """
    for index, char in enumerate(code):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return 0, index + 1
    return depth, None


def _as_lists(value: Any) -> Any:
    """Return ``value`` with every tuple, at any depth, converted to a list."""
    if isinstance(value, (list, tuple)):
        return [_as_lists(item) for item in value]
    return value


class POMDPParametersMixin(POMDPExtractorSupportMixin):
    """Verbatim parameter-parsing methods moved from ``POMDPExtractor``."""

    if TYPE_CHECKING:
        _dimension_sources: Dict[str, str]
        _matrix_file_root: Optional[Path]
        logger: logging.Logger
    CONTINUOUS_REQUIRED_KEYS = ("F", "H", "Q", "R", "prior_mean", "prior_cov")
    CONTINUOUS_OPTIONAL_KEYS = ("goal_mean", "control_gain")
    # Per-factor LGSSM keys (Kronecker ^([ABCD])_f(\d+)$ analogue), consumed
    # by render.continuous_common.extract_factored_continuous_spec.
    _FACTOR_CONTINUOUS_KEY = re.compile(
        r"^(F|H|Q|R|prior_mean|prior_cov|goal_mean|control_gain)_f(\d+)$"
    )
    _AGENT_CONTINUOUS_KEY = re.compile(
        r"^(F|H|Q|R|prior_mean|prior_cov|goal_mean|control_gain)_agent([1-9]\d*)$"
    )

    def _is_continuous_model(
        self, gnn_section: Optional[str], initial_params: Dict[str, Any]
    ) -> bool:
        """Continuous when the section says so or a linear-Gaussian block is declared.

        A per-factor linear-Gaussian block classifies continuous with or
        without the section, matching the render contract's factored path.
        """
        if gnn_section and "continuous" in gnn_section.lower():
            return True
        if any(self._FACTOR_CONTINUOUS_KEY.match(key) for key in initial_params):
            return True
        if any(self._AGENT_CONTINUOUS_KEY.match(key) for key in initial_params):
            return True
        return all(key in initial_params for key in ("F", "H", "Q", "R"))

    def _extract_continuous_dimensions(
        self,
        state_space_info: Dict[str, Any],
        initial_params: Dict[str, Any],
        model_parameters: Dict[str, Any],
    ) -> Tuple[int, int, int, Optional[int]]:
        """Dimensions of a linear-Gaussian model: n from F, m from H."""
        from gnn.extract.continuous_spec import JOINT_GAUSSIAN_CONTRACT

        if model_parameters.get("agent_coupling") == JOINT_GAUSSIAN_CONTRACT:
            from gnn.extract.joint_gaussian_spec import extract_joint_gaussian_spec

            joint = extract_joint_gaussian_spec(
                {
                    "initialparameterization": initial_params,
                    "model_parameters": model_parameters,
                }
            )
            self._dimension_sources = {
                "num_states": "joint_agent_state_axes",
                "num_observations": "joint_agent_observation_axes",
                "num_actions": "joint_agent_control_axes",
                "num_timesteps": "ModelParameters",
            }
            return (
                joint.system.n,
                joint.system.m,
                int(joint.control_matrix.shape[1]),
                joint.system.num_timesteps,
            )
        if any(self._AGENT_CONTINUOUS_KEY.fullmatch(key) for key in initial_params):
            from gnn.extract.continuous_spec import (
                extract_multi_agent_continuous_specs,
            )

            agents = extract_multi_agent_continuous_specs(
                {
                    "initialparameterization": initial_params,
                    "model_parameters": model_parameters,
                }
            )
            first = next(iter(agents.values()))
            self._dimension_sources = {
                "num_states": "per_agent_block",
                "num_observations": "per_agent_block",
                "num_actions": "declared_continuous_controls",
                "num_timesteps": "ModelParameters",
            }
            return (
                first.n,
                first.m,
                int(any(agent.has_control for agent in agents.values())),
                first.num_timesteps,
            )
        from gnn.extract.continuous_spec import (
            extract_continuous_spec,
            extract_factored_continuous_spec,
        )

        spec = {
            "initialparameterization": initial_params,
            "model_parameters": model_parameters,
        }
        factor_keys = [
            key for key in initial_params if self._FACTOR_CONTINUOUS_KEY.fullmatch(key)
        ]
        if factor_keys and not all(
            key in initial_params for key in self.CONTINUOUS_REQUIRED_KEYS
        ):
            validated_factors = extract_factored_continuous_spec(spec)
            first_factor = validated_factors.factors[0]
            states, observations, timesteps = (
                first_factor.n,
                first_factor.m,
                validated_factors.num_timesteps,
            )
            dimension_source = "per_factor_block"
        else:
            missing = [
                key
                for key in self.CONTINUOUS_REQUIRED_KEYS
                if key not in initial_params
            ]
            if missing:
                raise ValueError(
                    f"continuous model is missing linear-Gaussian parameters {missing}"
                )
            validated = extract_continuous_spec(spec)
            states, observations, timesteps = (
                validated.n,
                validated.m,
                validated.num_timesteps,
            )
            dimension_source = "variable_dimensions"
        self._dimension_sources = {
            "num_states": dimension_source,
            "num_observations": dimension_source,
            "num_actions": "declared_continuous_controls"
            if state_space_info.get("action_variables")
            else "default",
            "num_timesteps": "ModelParameters"
            if "num_timesteps" in model_parameters
            else "default",
        }
        return (
            states,
            observations,
            int(bool(state_space_info.get("action_variables"))),
            timesteps if "num_timesteps" in model_parameters else None,
        )

    def _collect_continuous_parameters(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Return the linear-Gaussian parameter block (no discrete stand-in)."""
        keys = self.CONTINUOUS_REQUIRED_KEYS + self.CONTINUOUS_OPTIONAL_KEYS
        out: Dict[str, Any] = {}
        for key in keys:
            if key in params:
                value = params[key]
                if key == "control_gain":
                    # scalar declared as {(v)} parses to [v]
                    if isinstance(value, (list, tuple)):
                        while isinstance(value, (list, tuple)) and len(value) == 1:
                            value = value[0]
                    value = float(value)
                out[key] = value
        for key in params:
            if self._FACTOR_CONTINUOUS_KEY.match(
                key
            ) or self._AGENT_CONTINUOUS_KEY.fullmatch(key):
                value = params[key]
                if key.startswith("control_gain_f"):
                    # scalar declared as {(v)} parses to [v] (per-factor twin)
                    if isinstance(value, (list, tuple)):
                        while isinstance(value, (list, tuple)) and len(value) == 1:
                            value = value[0]
                    value = float(value)
                out[key] = value
        return out

    def _collect_matrix_parameters(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Return all Active Inference matrices/vectors without collapsing factors."""
        matrices: Dict[str, Any] = {}
        for key, value in params.items():
            if key in {"A", "B", "C", "D", "E"} or any(
                key.startswith(f"{prefix}_") for prefix in ("A", "B", "C", "D", "E")
            ):
                matrices[key] = value
        return matrices

    def _build_matrix_provenance(
        self, matrices: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        """Describe where each extracted matrix came from and what shape it has."""
        return {
            key: {
                "source": "InitialParameterization",
                "shape": self._nested_shape(value),
                "derived": False,
            }
            for key, value in matrices.items()
        }

    def _describe_variables(
        self,
        variables: Optional[List[Dict[str, Any]]],
        fallback_prefix: str,
    ) -> List[Dict[str, Any]]:
        """Create factor/modality/control descriptors from parsed variables.

        Every descriptor carries 'role': 'factor' or 'bookkeeping'. Bookkeeping
        entries are next-state/next-observation aliases matching *_prime and
        the policy symbol π/pi; the action variable u is a real factor. Lists
        keep ALL entries; the num_* counts on POMDPStateSpace exclude
        bookkeeping.
        """
        descriptors: list[Any] = []
        for index, variable in enumerate(variables or []):
            name = variable.get("name") or f"{fallback_prefix}_{index}"
            name_lower = str(name).lower()
            if fallback_prefix == "state_factor" and not name_lower.startswith("s"):
                continue
            if fallback_prefix == "observation_modality" and not name_lower.startswith(
                "o"
            ):
                continue
            if (
                fallback_prefix == "control_factor"
                and name_lower not in {"u", "π", "pi"}
                and not name_lower.startswith("pi")
            ):
                continue
            dimensions = variable.get("dimensions") or []
            size = next((dim for dim in dimensions if isinstance(dim, int)), None)
            is_bookkeeping = name_lower.endswith("_prime") or (
                fallback_prefix == "control_factor" and name_lower in {"π", "pi"}
            )
            descriptors.append(
                {
                    "name": name,
                    "size": size,
                    "dimensions": dimensions,
                    "type": variable.get("type"),
                    "comment": variable.get("comment"),
                    "index": index,
                    "role": "bookkeeping" if is_bookkeeping else "factor",
                }
            )
        return descriptors

    def _is_passive_model(
        self,
        *,
        model_parameters: Dict[str, Any],
        initial_params: Dict[str, Any],
        num_actions: int,
        connections: List[Tuple[str, str, str]],
    ) -> bool:
        """Detect passive HMM/Markov models that have no control-dependent choices."""
        model_type = str(model_parameters.get("model_type", "")).lower()
        if any(term in model_type for term in ("hmm", "markov", "passive")):
            return True
        if int(num_actions) == 1:
            return True
        b_matrix = initial_params.get("B")
        if b_matrix is not None and len(self._nested_shape(b_matrix)) == 2:
            return True
        return False

    def _declared_parameter_shapes(
        self, state_space: str
    ) -> Dict[str, Tuple[int, ...]]:
        """Return integer ``StateSpaceBlock`` dimensions by variable name.

        Covers every declaration, including the ``A``-``G`` parameters the
        state-space categorizer skips. Symbolic declarations are left out.
        """
        from gnn.schemas.matrix_literal import numeric_declared_shape

        shapes: Dict[str, Tuple[int, ...]] = {}
        for raw_line in state_space.split("\n"):
            match = _DECLARATION.match(raw_line.strip())
            if match is None:
                continue
            tokens = [
                token.strip()
                for token in match.group("dims").split(",")
                if token.strip() and "=" not in token
            ]
            shape = numeric_declared_shape(tokens)
            if shape is not None:
                shapes[match.group("name")] = shape
        return shapes

    def _parse_braced_value(
        self, text: str, declared_shape: Optional[Tuple[int, ...]]
    ) -> Any:
        """Parse one braced ``InitialParameterization`` value.

        Numeric literals go through the shared reader
        ``gnn.schemas.matrix_literal.parse_matrix_literal`` (read against the
        declaration); anything else keeps the structured-literal handling.
        """
        from gnn.schemas.matrix_literal import (
            MatrixLiteralError,
            parse_matrix_literal,
        )

        try:
            return parse_matrix_literal(text, declared_shape)
        except MatrixLiteralError as exc:
            self.logger.debug("Not a numeric matrix literal: %s", exc)
        inner = text.strip()[1:-1]
        return self._parse_parameter_value(" ".join(inner.split("\n")))

    def _parse_initial_parameterization(
        self,
        content: str,
        declared_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
    ) -> Dict[str, Any]:
        """Parse InitialParameterization section.

        ``declared_shapes`` (see :meth:`_declared_parameter_shapes`) directs
        how ambiguous matrix literals are read: a declared vector stays a
        vector and a declared 1xN matrix stays a matrix.
        """
        params: dict[Any, Any] = {}
        shapes = declared_shapes or {}

        lines = content.split("\n")
        current_param: Optional[str] = None
        current_lines: List[str] = []
        depth = 0

        def close_block(line_no: int) -> None:
            assert current_param is not None
            try:
                params[current_param] = self._parse_braced_value(
                    "\n".join(current_lines), shapes.get(current_param)
                )
            except (ValueError, SyntaxError) as e:
                self._record_parameter_failure(current_param, e, line_no)
            except Exception as e:  # unexpected — still never dropped
                self._record_parameter_failure(current_param, e, line_no)

        for line_no, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()

            # Skip comments
            if line.startswith("#") or not line:
                continue

            if current_param is not None:
                # Continue a braced value until its braces balance; ``#``
                # comments inside the literal never reach the value.
                code = line.split("#", 1)[0]
                depth, end = _close_braces(code, depth)
                current_lines.append(code if end is None else code[:end])
                if end is not None:
                    close_block(line_no)
                    current_param = None
                    current_lines = []
                continue

            braced = _BRACED_ASSIGNMENT.match(line)
            if braced is not None:
                param_name = braced.group("name").strip()
                raw_value = braced.group("value").strip()
                raw_inner = raw_value[1:-1].strip() if raw_value.endswith("}") else ""
                if ":" in raw_inner:
                    try:
                        params[param_name] = self._parse_assignment_value(raw_value)
                    except (ValueError, SyntaxError) as e:
                        self._record_parameter_failure(param_name, e, line_no)
                    except Exception as e:  # unexpected — still never dropped
                        self._record_parameter_failure(param_name, e, line_no)
                    continue

                code = raw_value.split("#", 1)[0]
                current_param = param_name
                depth, end = _close_braces(code, 0)
                current_lines = [code if end is None else code[:end]]
                if end is not None:
                    close_block(line_no)
                    current_param = None
                    current_lines = []

            elif "=" in line:
                param_name, raw_value = line.split("=", 1)
                param_name = param_name.strip()
                raw_value = raw_value.strip()
                if not param_name:
                    continue
                try:
                    params[param_name] = self._parse_unbraced_value(
                        raw_value, shapes.get(param_name)
                    )
                except (ValueError, SyntaxError) as e:
                    self._record_parameter_failure(param_name, e, line_no)
                except Exception as e:  # unexpected — still never dropped
                    self._record_parameter_failure(param_name, e, line_no)

        return params

    def _parse_unbraced_value(
        self, raw_value: str, declared_shape: Optional[Tuple[int, ...]]
    ) -> Any:
        """Read a matrix file reference, or any other unbraced value.

        See ``gnn.utils.runtime_safety.matrix_file`` for ``@file(...)``. The array becomes
        nested lists, the form every later stage accepts.
        """
        from gnn.schemas.matrix_literal import declared_shape_agrees, format_shape
        from gnn.utils.runtime_safety.matrix_file import (
            MatrixFileError,
            load_matrix_file,
            parse_matrix_file_reference,
        )

        reference = parse_matrix_file_reference(raw_value)
        if reference is None:
            return self._parse_assignment_value(raw_value)
        array = load_matrix_file(reference, self._matrix_file_root)
        if declared_shape is not None and not declared_shape_agrees(
            array.shape, declared_shape
        ):
            raise MatrixFileError(
                f"matrix file {reference.path!r} has shape "
                f"{format_shape(array.shape)}, declared {format_shape(declared_shape)}"
            )
        return array.tolist()

    def _parse_assignment_value(self, value_str: str) -> Any:
        """Parse a complete InitialParameterization assignment value."""
        from gnn.schemas.matrix_literal import bare_parameter_label

        value_str = value_str.strip()
        label = bare_parameter_label(value_str)
        if label is not None:
            return label
        if value_str.startswith("{") and value_str.endswith("}"):
            inner = value_str[1:-1].strip()
            if ":" not in inner:
                value_str = inner
        return self._parse_parameter_value(value_str)

    def _parse_parameter_value(self, value_str: str) -> Any:
        """Parse parameter value string into appropriate data structure."""

        value_str = value_str.strip()

        # Handle simple numeric values
        try:
            if re.match(r"^[-+]?\d*\.\d+$", value_str):
                return float(value_str)
            if re.match(r"^[-+]?\d+$", value_str):
                return int(value_str)
        except ValueError:
            self.logger.debug(
                "Value '%s' is not a simple numeric, trying structured formats",
                value_str[:40],
            )

        # Handle structured data (tuples/nested lists)
        if "(" in value_str or "[" in value_str:
            try:
                try:
                    from gnn.utils.runtime_safety.safe_eval import (
                        MATRIX_MAX_LEN,
                        safe_literal_eval,
                    )
                except ImportError as e:
                    # Heavy pipeline not importable: eval-free path keeps
                    # working; a broken/suspicious safe_eval is a structured
                    # GNN-E006 fault, never a silent drop.
                    raise ImportError(
                        f"gnn.utils.runtime_safety.safe_eval unavailable ({e}); cannot safely "
                        "evaluate structured parameter literal"
                    ) from e

                # Convert ( ) to [ ] for literal_eval if needed, or just let it handle tuples
                # Better to convert to a standard format
                clean_str = value_str.replace("(", "[").replace(")", "]")
                # Handle cases like ( (1,2), (3,4) ) -> [ [1,2], [3,4] ]
                # Remove extra commas if any (e.g., from trailing commas in GNN)
                clean_str = re.sub(r",\s*\]", "]", clean_str)
                # Matrix/tensor literals are shallow but legitimately large
                # (scaling-study B tensors reach ~2.6M chars), so use the
                # matrix length bound rather than the scalar default.
                # A trailing comma (``{(a,b),}``, the 1xN matrix spelling)
                # evaluates to a tuple; return lists at every depth.
                return cast(
                    "list[Any] | float | int",
                    _as_lists(safe_literal_eval(clean_str, max_len=MATRIX_MAX_LEN)),
                )
            except (ValueError, SyntaxError) as e:
                self.logger.warning(
                    f"ast.literal_eval failed for {value_str}: {e}. Falling back to manual parsing."
                )
                fallback = self._parse_nested_structure_safe(value_str)
                junk = self._find_string_tokens(fallback)
                if junk:
                    # Non-numeric tokens inside a bracketed literal are a
                    # genuine parse failure (e.g. '(0.05, 0.9, oops)'), not a
                    # tolerated string value: raise so the parameter is
                    # recorded as a structured parse_error, never silently
                    # degraded.
                    raise ValueError(
                        f"non-numeric token(s) {junk} in matrix literal"
                    ) from e
                return fallback

    @staticmethod
    def _find_string_tokens(value: Any) -> List[str]:
        """Collect string tokens that leaked into a parsed numeric structure."""
        found: List[str] = []
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                found.extend(POMDPParametersMixin._find_string_tokens(item))
        return found

    def _parse_nested_structure_safe(self, value_str: str) -> List:
        """
        Robust manual parser for nested structures as a last resort.
        Handles nested parentheses/brackets by tracking depth.
        """
        value_str = value_str.strip()
        if not value_str:
            return []

        result: list[Any] = []
        current = ""
        depth = 0

        # Normalize delimiters
        value_str = value_str.replace("(", "[").replace(")", "]")

        if value_str.startswith("[") and value_str.endswith("]"):
            content = value_str[1:-1].strip()
        else:
            content = value_str

        i = 0
        while i < len(content):
            char = content[i]
            if char == "[":
                if depth == 0:
                    start_idx = i
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    # Found a complete nested group
                    group = content[start_idx : i + 1]
                    result.append(self._parse_nested_structure_safe(group))
            elif char == "," and depth == 0:
                if current.strip():
                    try:
                        val = current.strip()
                        if "." in val:
                            result.append(float(val))
                        else:
                            result.append(int(val))
                    except ValueError:
                        result.append(current.strip())
                    current = ""
            elif depth == 0:
                current += char
            i += 1

        if current.strip():
            try:
                val = current.strip()
                if "." in val:
                    result.append(float(val))
                else:
                    result.append(int(val))
            except ValueError:
                result.append(current.strip())

        return result
