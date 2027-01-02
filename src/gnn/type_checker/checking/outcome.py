"""Typed outcome of a directory type-check run.

:meth:`GNNTypeChecker.validate_gnn_files_outcome` returns the enum and the
pipeline uses its :attr:`exit_code`. The public
:meth:`GNNTypeChecker.validate_gnn_files` returns :attr:`sentinel` as literal
``True``, ``2``, or ``False``. Typed callers can check :attr:`succeeded` or compare
against the enum members.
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
        """The public directory check's return value: True, 2 or False."""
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
        """Equal an outcome or its compatibility sentinel, not a process exit code.

        ``PASSED`` equals ``True`` and ``FAILED`` equals ``False``. ``bool``
        is an ``int`` subclass, so those comparisons must not also accept
        ``1`` and ``0``: a passed check is not exit code 1, and a failed
        check is not exit code 0. Only the warnings sentinel equals a
        non-boolean integer.
        """
        if isinstance(other, TypeCheckOutcome):
            return self is other
        if isinstance(other, bool):
            return self.sentinel is other
        if type(other) is int:
            return type(self.sentinel) is int and self.sentinel == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.sentinel)


_EXIT_CODES = {"passed": 0, "warnings": 2, "failed": 1}
_SENTINELS: dict[str, bool | int] = {"passed": True, "warnings": 2, "failed": False}

__all__ = ["TypeCheckOutcome"]
