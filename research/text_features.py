"""Simple, readable measures of how a call sounds. Word lists were written for this project."""

from __future__ import annotations

import math
import re

WORDS = {
    "uncertain": """uncertain uncertainty uncertainties volatile volatility unpredictable unclear
        risk risks depends depending fluctuate fluctuations variability unknown""",
    "hedge": """may might could possibly perhaps probably somewhat approximately roughly maybe
        appears seems likely believe think""",
    "negative": """decline declined declines decrease decreased weak weaker weakness soft softer
        softness pressure pressures headwind headwinds challenging challenges difficult loss losses
        lower disappointing disappointed delay delayed delays impairment restructuring shortfall
        slowdown slower adverse adversely""",
    "positive": """growth grew strong stronger strength record improved improvement improving
        increase increased momentum exceeded outperformed pleased excellent robust solid gains
        tailwind tailwinds accelerate accelerating opportunity opportunities""",
    "forward": """will expect expects expected anticipate anticipates guidance outlook forecast
        target targets plan plans next future""",
}
_SETS = {name: frozenset(words.split()) for name, words in WORDS.items()}
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_NUMBER = re.compile(r"\d[\d,.]*")
NAMES = [*_SETS, "numbers", "log_length"]


def text_features(text: str) -> list[float]:
    """Rates per 1,000 words in the order of ``NAMES``, with the log word count last."""
    words = _WORD.findall(text.lower())
    n = max(len(words), 1)
    rates = [1000 * sum(w in group for w in words) / n for group in _SETS.values()]
    return [*rates, 1000 * len(_NUMBER.findall(text)) / n, math.log(n)]
