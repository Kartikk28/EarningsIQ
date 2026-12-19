"""Which financial metric does a piece of text talk about?

Plain word overlap treats "annual recurring revenue" as a match for "revenue". Here the
longest known name wins, so the two stay different metrics.
"""

from __future__ import annotations

import re

_NAMES: dict[str, tuple[str, ...]] = {
    "annual recurring revenue": ("annual recurring revenue", "arr"),
    "software revenue": (
        "recurring software revenue",
        "software revenue",
        "recurring revenue",
        "subscription revenue",
    ),
    "hardware revenue": ("hardware revenue", "hardware sales"),
    "revenue": ("total revenue", "net revenue", "revenue", "revenues", "sales", "topline"),
    "gross margin": ("gross margin", "gross margins"),
    "software gross margin": ("software gross margin", "hardware gross margin"),
    "operating margin": ("operating margin", "operating margins"),
    "operating income": ("operating income", "operating profit"),
    "net income": ("net income", "net profit"),
    "operating expenses": ("operating expenses", "opex"),
    "free cash flow": ("free cash flow", "fcf"),
    "ebitda": ("adjusted ebitda", "ebitda"),
    "earnings per share": ("earnings per share", "eps"),
    "dividend": ("dividend", "dividends"),
    "capital expenditures": ("capital expenditures", "capital expenditure", "capex"),
    "tax rate": ("effective tax rate", "tax rate"),
    "backlog": ("order backlog", "backlog"),
    "churn": ("customer churn", "churn"),
    "net revenue retention": ("net revenue retention", "net dollar retention"),
    "interest": ("interest rate", "interest expense"),
    "sales and marketing": ("sales and marketing",),
    "headcount": ("headcount", "employees"),
}
_LOOKUP = {name: metric for metric, names in _NAMES.items() for name in names}
_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, _LOOKUP), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def mentions(text: str) -> list[tuple[int, int, str]]:
    """(start, end, metric) for each metric named, longest name first at any position."""
    return [(m.start(), m.end(), _LOOKUP[m.group(1).lower()]) for m in _PATTERN.finditer(text)]


def metrics_asked(question: str) -> set[str]:
    """Metrics in a question, including split names: "the hardware piece of revenue"."""
    asked = metrics_in(question)
    words = set(re.findall(r"[a-z]+", question.lower()))
    for metric in _NAMES:
        base = metric.rsplit(" ", 1)[-1]
        if " " in metric and base in asked and set(metric.split()) <= words:
            asked = (asked - {base}) | {metric}
    return asked


_FORWARD = re.compile(
    r"\b(expect\w*|guid\w+|outlook|target\w*|forecast\w*|assum\w+|next (?:year|quarter)|"
    r"long[- ]term)\b",
    re.IGNORECASE,
)


def is_forward(text: str) -> bool:
    """Guidance and targets, as opposed to reported results."""
    return bool(_FORWARD.search(text))


def metrics_in(text: str) -> set[str]:
    return {metric for _, _, metric in mentions(text)}
