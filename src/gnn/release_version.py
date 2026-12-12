"""Git tag and package-version spelling for stable GNN releases."""

from __future__ import annotations

import re
from datetime import date
from typing import TypeGuard

_PACKAGE_DATE = re.compile(
    r"([1-9][0-9]{3})\.([1-9][0-9]?)\.([1-9][0-9]?)(\.[1-9][0-9]*)?"
)
_GIT_DATE = re.compile(r"v([1-9][0-9]{3})\.([0-9]{2})\.([0-9]{2})(\.[1-9][0-9]*)?")
_LEGACY_PACKAGE = re.compile(r"(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}")
_LEGACY_TAG = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+(?:[-.][A-Za-z0-9]+)*")
_CALVER_YEAR = re.compile(r"v?[1-9][0-9]{3}\.")


def _calendar_date(match: re.Match[str]) -> date:
    year, month, day = match.group(1, 2, 3)
    return date(int(year), int(month), int(day))


def tag_for_package_version(version: str) -> str:
    """Return the padded Git tag for a normalized package version."""
    if _CALVER_YEAR.match(version) is not None:
        match = _PACKAGE_DATE.fullmatch(version)
        if match is None:
            raise ValueError(
                "use YYYY.M.D or YYYY.M.D.N for a normalized CalVer package version"
            )
        day = _calendar_date(match).isoformat().replace("-", ".")
        return f"v{day}{match[4] or ''}"
    if _LEGACY_PACKAGE.fullmatch(version) is None:
        raise ValueError("the release requires a stable package version")
    return f"v{version}"


def is_release_tag(tag: object) -> TypeGuard[str]:
    """Validate a padded UTC calendar tag or an existing legacy tag."""
    if not isinstance(tag, str):
        return False
    if _CALVER_YEAR.match(tag) is None:
        return _LEGACY_TAG.fullmatch(tag) is not None
    match = _GIT_DATE.fullmatch(tag)
    if match is None:
        return False
    try:
        _calendar_date(match)
    except ValueError:
        return False
    return True
