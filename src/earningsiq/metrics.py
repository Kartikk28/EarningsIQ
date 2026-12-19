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
    "hardware revenue": ("hardware revenue",),
    "revenue": ("total revenue", "net revenue", "revenue", "revenues", "sales", "topline"),
    "gross margin": ("gross margin", "gross margins"),
    "operating margin": ("operating margin", "operating margins"),
    "operating income": ("operating income", "operating profit"),
    "net income": ("net income", "net profit"),
    "operating expenses": ("operating expenses", "opex"),
    "free cash flow": ("free cash flow", "fcf"),
}
_LOOKUP = {name: metric for metric, names in _NAMES.items() for name in names}
_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, _LOOKUP), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def mentions(text: str) -> list[tuple[int, int, str]]:
    """(start, end, metric) for each metric named, longest name first at any position."""
    return [(m.start(), m.end(), _LOOKUP[m.group(1).lower()]) for m in _PATTERN.finditer(text)]


def metrics_in(text: str) -> set[str]:
    return {metric for _, _, metric in mentions(text)}
