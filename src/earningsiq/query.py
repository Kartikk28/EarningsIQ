"""Read the period out of a question: "total revenue in Q2?" should search the Q2 call."""

from __future__ import annotations

import re
from dataclasses import replace

from earningsiq.store.base import SearchFilters

_QUARTER = re.compile(
    r"\bQ([1-4])\b|\b(first|second|third|fourth) (?:fiscal )?quarter\b", re.IGNORECASE
)
_YEAR = re.compile(r"\b(?:FY\s?|fiscal (?:year )?)?(20\d\d)\b", re.IGNORECASE)
_ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4}
# Guidance for Q4 is given on the Q3 call, so the period names the topic, not the call.
_FORWARD = re.compile(
    r"\b(guid\w*|outlook|forecast\w*|expect\w*|project\w*|target\w*|will)\b", re.IGNORECASE
)


def infer_period(question: str, filters: SearchFilters | None) -> SearchFilters | None:
    """Filters with the question's period added, or None if there is nothing to add."""
    base = filters or SearchFilters()
    if base.fiscal_quarter is not None or _FORWARD.search(question):
        return None
    quarters = {int(m[1]) if m[1] else _ORDINAL[m[2].lower()] for m in _QUARTER.finditer(question)}
    if len(quarters) != 1:  # none, or a comparison of several
        return None
    years = {int(m[1]) for m in _YEAR.finditer(question)}
    year = years.pop() if len(years) == 1 and base.fiscal_year is None else base.fiscal_year
    return replace(base, fiscal_quarter=quarters.pop(), fiscal_year=year)
