"""Read the period out of a question: "total revenue in Q2?" should search the Q2 call."""

from __future__ import annotations

import re
from dataclasses import replace

from earningsiq.store.base import SearchFilters

_QUARTER = re.compile(
    r"\bQ([1-4])\b|\b(first|second|third|fourth)[- ](?:fiscal )?quarter\b", re.IGNORECASE
)
_YEAR = re.compile(r"\b(?:FY\s?|fiscal (?:year )?)?(20\d\d)\b", re.IGNORECASE)
_ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4}
# Guidance for Q4 is given on the Q3 call, so the period names the topic, not the call.
_FORWARD = re.compile(
    r"\b(guid\w*|outlook|forecast\w*|expect\w*|project\w*|target\w*|will)\b", re.IGNORECASE
)


_ORDINAL_QUARTER = re.compile(r"\b(first|second|third|fourth)[- ]quarter\b", re.IGNORECASE)
_FISCAL_YEAR = re.compile(r"\b(?:FY|fiscal (?:year )?)\s?'?(?:20)?(\d\d)\b", re.IGNORECASE)
_SHORTHAND = [
    (re.compile(rf"\b{short}\b", re.IGNORECASE), full)
    for short, full in (
        ("ARR|annuali[sz]ed recurring revenue", "annual recurring revenue"),
        ("FCF", "free cash flow"),
        ("GM", "gross margin"),
        ("EBIT", "operating income"),
        ("EPS", "earnings per share"),
        ("opex", "operating expenses"),
        ("capex|capital spending", "capital expenditures"),
        ("R&D|R and D", "research and development"),
        ("top[- ]?line", "revenue"),
        ("YoY|year on year", "year over year"),
        ("guiding|guided|guide", "guidance"),
    )
]


def expand_shorthand(question: str) -> str:
    """Write out what analysts abbreviate: "Q3 FY26 FCF" -> "Q3 fiscal 2026 free cash flow"."""
    for pattern, full in _SHORTHAND:
        question = pattern.sub(full, question)
    question = _ORDINAL_QUARTER.sub(lambda m: f"Q{_ORDINAL[m[1].lower()]}", question)
    return _FISCAL_YEAR.sub(lambda m: f"fiscal 20{m[1]}", question)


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
