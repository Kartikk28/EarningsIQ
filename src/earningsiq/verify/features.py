"""Features that describe how well each figure in a passage fits a claim.

The claim's own number is masked before anything is computed, so a score depends on the
words around the gap and the words around each figure, never on the claimed value.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# Frozen with the trained model: changing this pattern changes the features, so retrain.
_FIGURE = re.compile(
    r"(?<![\w.,])(?P<currency>\$)?(?P<number>\d[\d,]*(?:\.\d+)?)"
    r"(?:[\s-]*(?P<unit>%|percent\b|basis points?\b|bps\b|thousand\b|million\b|billion\b"
    r"|trillion\b|[KMB]\b))?",
    re.IGNORECASE,
)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9}
_SCALE["trillion"] = 1e12

Matrix = NDArray[np.float64]

KINDS = ("percent", "bps", "currency", "scaled", "plain")
_AMOUNTS = {"currency", "scaled", "plain"}
_MONTH_BEFORE = re.compile(
    r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FigureSpan:
    """A number in a text: where it is, what it is worth and what type it is."""

    start: int
    end: int
    value: float
    kind: str
    raw: str

    def equals(self, other: FigureSpan) -> bool:
        """Same quantity, however it is written ($412M, $412 million, 412 million)."""
        same_type = self.kind == other.kind or {self.kind, other.kind} <= _AMOUNTS
        return same_type and abs(self.value - other.value) < 1e-6


def find_figures(text: str) -> list[FigureSpan]:
    """Figures with positions, using the number formats the model was trained on.

    Days of the month ("March 31") are skipped too: they are never a rival figure.
    """
    spans = []
    for m in _FIGURE.finditer(text):
        value = float(m["number"].replace(",", ""))
        unit = (m["unit"] or "").lower()
        if unit in ("%", "percent"):
            kind = "percent"
        elif unit.startswith("basis") or unit == "bps":
            kind = "bps"
        else:
            kind = "currency" if m["currency"] else "scaled" if unit else "plain"
            value *= _SCALE.get(unit, 1.0)
            if kind == "plain" and value.is_integer():
                if value <= 12 or 1900 <= value <= 2100:
                    continue
                if _MONTH_BEFORE.search(text[: m.start()]):
                    continue
        spans.append(FigureSpan(m.start(), m.end(), round(value, 6), kind, m.group(0).strip()))
    return spans


_TOKEN = re.compile(r"[A-Za-z][A-Za-z&'-]*|\d[\d,.]*|[;,.()]")
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
_STOP = frozenset(
    "the a an of in to and for was were is are what how much many did does do as at on by with "
    "from its their our we that this which be been has have had it or during company".split()
)
_ORDINALS = {"first": "q1", "second": "q2", "third": "q3", "fourth": "q4"}
_SUFFIXES = ("ing", "ies", "ed", "es", "s")
_BEFORE = ("to", "from", "of", "by", "versus", "and", "between", "increased", "decreased")
_AFTER = ("to", "from", "compared", "and", "or", "in")
_CUES = {
    "percent": re.compile(r"percent|%|rate|margin"),
    "per_share": re.compile(r"per share|\beps\b"),
    "change": re.compile(r"increase|decrease|change|rose|fell|grew|growth|\bup\b|\bdown\b"),
    "count": re.compile(r"shares|units|number|how many"),
    "outlook": re.compile(r"expect|sees|guid|outlook"),
}
_FAR = 999.0

OVERLAP = (
    "overlap_sentence",
    "overlap_before_5",
    "overlap_before_12",
    "overlap_after_5",
    "overlap_after_12",
    "overlap_since_last_figure",
    "overlap_until_next_figure",
    "left_context",
    "right_context",
    "overlap_passage",
    "proximity",
    "nearest_claim_word",
)
PERIOD = (
    "claim_has_year",
    "next_year_matches",
    "previous_year_matches",
    "matching_year_distance",
    "next_year_distance",
    "previous_year_distance",
    "respectively_matches",
)
PRIOR = (
    "index_in_sentence",
    "figures_in_sentence",
    "index_in_passage",
    "figures_in_passage",
    "same_type_in_passage",
    *(f"is_{k}" for k in KINDS),
    *(f"before_{w}" for w in _BEFORE),
    *(f"after_{w}" for w in _AFTER),
)
CUES = tuple(f"claim_cue_{k}" for k in _CUES)
FEATURES = OVERLAP + PERIOD + PRIOR + CUES


def _term(word: str) -> str | None:
    """Crudely stemmed content word, or None for stop words, numbers and punctuation."""
    lower = word.lower()
    if not lower[0].isalpha() or lower in _STOP:
        return None
    if lower in _ORDINALS:
        return _ORDINALS[lower]
    lower = lower.strip("'-")
    for suffix in _SUFFIXES:
        if lower.endswith(suffix) and len(lower) - len(suffix) >= 3:
            return lower[: -len(suffix)]
    return lower


def terms(text: str) -> list[str]:
    return [t for t in (_term(m.group(0)) for m in _TOKEN.finditer(text)) if t]


@dataclass(frozen=True)
class Idf:
    """Word weights: rare words say more about which figure is meant."""

    weights: Mapping[str, float]
    default: float

    @classmethod
    def fit(cls, passages: Iterable[str]) -> Idf:
        unique = set(passages)
        counts = Counter(t for p in unique for t in set(terms(p)))
        n = len(unique) + 1
        return cls({t: math.log(n / (c + 0.5)) for t, c in sorted(counts.items())}, math.log(n))

    def total(self, words: Iterable[str]) -> float:
        # Sorted, because float addition order would otherwise follow the hash seed.
        return sum(self.weights.get(w, self.default) for w in sorted(words))


def figure_features(
    claim: str, mask: tuple[int, int] | None, passage: str, figures: list[FigureSpan], idf: Idf
) -> Matrix:
    """One row per figure in ``passage``; columns are ``FEATURES``.

    ``mask`` is the position of the claimed figure. Without one (a question, in the
    TAT-QA experiment) the whole claim counts as context.
    """
    if mask:
        before, after = claim[: mask[0]], claim[mask[1] :]
        left, right = set(terms(before)[-6:]), set(terms(after)[:4])
        claim = f"{before} {after}"
    else:
        left = right = set(terms(claim))
    wanted = set(terms(claim))
    total = idf.total(wanted) or 1.0
    claim_years = set(_YEAR.findall(claim))
    cues = [float(bool(p.search(claim.lower()))) for p in _CUES.values()]

    matches = list(_TOKEN.finditer(passage))
    starts = [m.start() for m in matches]
    words = [m.group(0).lower() for m in matches]
    stems = [_term(w) for w in words]
    sentence_of = []
    sentence = 0
    for word in words:
        sentence_of.append(sentence)
        sentence += word == "."
    years = [(m.start(), m.group(0)) for m in _YEAR.finditer(passage)]
    # +1 because a figure may start with "$", which is not a token.
    at = [max(bisect_right(starts, f.start + 1) - 1, 0) for f in figures]

    def overlap(context: set[str], lo: int, hi: int) -> float:
        found = {s for s in stems[max(lo, 0) : max(hi, 0)] if s} & context
        return idf.total(found) / total

    rows = []
    for j, (figure, t) in enumerate(zip(figures, at, strict=True)):
        lo = hi = t
        while lo > 0 and sentence_of[lo - 1] == sentence_of[t]:
            lo -= 1
        while hi + 1 < len(words) and sentence_of[hi + 1] == sentence_of[t]:
            hi += 1
        last = max((x for x in at if x < t), default=-1)
        following = min((x for x in at if x > t), default=len(words))

        nearest: dict[str, int] = {}
        for i, stem in enumerate(stems):
            if stem in wanted and stem is not None:
                gap = abs(i - t) + (0 if sentence_of[i] == sentence_of[t] else 10)
                nearest[stem] = min(nearest.get(stem, 99), gap)
        near = sum(
            idf.weights.get(s, idf.default) / (1 + gap) for s, gap in sorted(nearest.items())
        )
        row: list[float] = [
            overlap(wanted, lo, hi + 1),
            overlap(wanted, t - 5, t),
            overlap(wanted, t - 12, t),
            overlap(wanted, t + 1, t + 6),
            overlap(wanted, t + 1, t + 13),
            overlap(wanted, max(lo, last), t),
            overlap(wanted, t + 1, min(hi + 1, following)),
            overlap(left, t - 6, t),
            overlap(right, t + 1, t + 5),
            overlap(wanted, 0, len(words)),
            near / total,
            float(min(nearest.values(), default=99)),
        ]

        ahead = min(((p - figure.start, y) for p, y in years if p > figure.start), default=None)
        behind = min(((figure.start - p, y) for p, y in years if p <= figure.start), default=None)
        matching = [abs(p - figure.start) for p, y in years if y in claim_years]
        siblings = [i for i, x in enumerate(at) if sentence_of[x] == sentence_of[t]]
        place = siblings.index(j)
        span = passage[starts[lo] : matches[hi].end() + 1]
        listed = _YEAR.findall(span)
        row += [
            float(bool(claim_years)),
            float(ahead is not None and ahead[1] in claim_years),
            float(behind is not None and behind[1] in claim_years),
            float(min(matching, default=_FAR)),
            float(ahead[0]) if ahead else _FAR,
            float(behind[0]) if behind else _FAR,
            float("respectively" in span and place < len(listed) and listed[place] in claim_years),
        ]

        previous, upcoming = words[max(0, t - 3) : t], words[t + 1 : t + 4]
        row += [
            float(place),
            float(len(siblings)),
            float(j),
            float(len(figures)),
            float(sum(f.kind == figure.kind for f in figures)),
            *(float(figure.kind == k) for k in KINDS),
            *(float(w in previous) for w in _BEFORE),
            *(float(w in upcoming) for w in _AFTER),
        ]
        rows.append(row + cues)
    return np.asarray(rows, dtype=np.float64).reshape(len(rows), len(FEATURES))
