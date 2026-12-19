"""Scoring helpers. Pure functions, so every number in the report is testable."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


def contains(text: str, needle: str) -> bool:
    """Case-insensitive match that does not find "71%" inside "171%"."""
    return bool(re.search(r"(?<![\w.,])" + re.escape(needle) + r"(?!\w)", text, re.IGNORECASE))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion; behaves at 0% and 100% with small n."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Rate:
    successes: int
    n: int

    @classmethod
    def of(cls, outcomes: list[bool]) -> Rate:
        return cls(sum(outcomes), len(outcomes))

    @property
    def value(self) -> float:
        return self.successes / self.n if self.n else 0.0

    def __str__(self) -> str:
        low, high = wilson_interval(self.successes, self.n)
        return f"{self.successes}/{self.n} ({self.value:.0%}, CI {low:.0%}–{high:.0%})"
