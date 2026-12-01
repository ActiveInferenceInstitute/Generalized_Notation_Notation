"""Typed outcome of a directory type-check run.

:meth:`GNNTypeChecker.validate_gnn_files` returns a :class:`TypeCheckOutcome`.
It used to return the bare pipeline sentinel ``True`` / ``2`` / ``False``; the
enum keeps comparing and testing like that sentinel so existing callers keep
working:

- ``outcome == True``, ``outcome == 2`` and ``outcome == False`` compare the
  sentinel (``bool(outcome)`` is false only for :attr:`FAILED`, as ``2`` was
  truthy), and ``hash(outcome)`` equals ``hash(outcome.sentinel)``;
- ``outcome is True`` no longer holds: compare with
  ``outcome is TypeCheckOutcome.PASSED`` or use :attr:`succeeded`.

Pipeline code passes :attr:`exit_code` to the step runner.
"""

from __future__ import annotations

from enum import Enum


class TypeCheckOutcome(Enum):
    """``PASSED`` (exit 0), ``WARNINGS`` (exit 2) or ``FAILED`` (exit 1)."""

    PASSED = "passed"
    WARNINGS = "warnings"
    FAILED = "failed"

    @property
    def exit_code(self) -> int:
        """Pipeline exit code: 0, 2 (success with warnings) or 1."""
        return _EXIT_CODES[self.value]

    @property
    def succeeded(self) -> bool:
        """Whether every discovered file validated (``PASSED`` only)."""
        return self is TypeCheckOutcome.PASSED

    @property
    def sentinel(self) -> bool | int:
        """The untyped return value this outcome replaces: True, 2 or False."""
        return _SENTINELS[self.value]

    @classmethod
    def from_sentinel(cls, value: object) -> TypeCheckOutcome:
        """Classify an outcome or an untyped sentinel strictly.

        Only an outcome, literal ``True`` (passed) and the non-boolean integer
        ``2`` (warnings) are accepted; every other value — ``False``, ``0``,
        ``None`` — is a failure, so ``False == 0`` can never read as success.
        """
        if isinstance(value, cls):
            return value
        if value is True:
            return cls.PASSED
        if type(value) is int and value == 2:
            return cls.WARNINGS
        return cls.FAILED

    def __bool__(self) -> bool:
        return self is not TypeCheckOutcome.FAILED

    def __eq__(self, other: object) -> bool:
        if isinstance(other, TypeCheckOutcome):
            return self is other
        if isinstance(other, int):  # bool is an int
            return self.sentinel == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.sentinel)


_EXIT_CODES = {"passed": 0, "warnings": 2, "failed": 1}
_SENTINELS: dict[str, bool | int] = {"passed": True, "warnings": 2, "failed": False}

__all__ = ["TypeCheckOutcome"]
