"""What did management promise, and what happened?

On each call executives report results for the quarter that ended and give guidance for the
ones ahead, usually as a range. This module pulls both out of the text and lines up each
promise with the result that arrived on a later call.

Only the wording "metric, then figure" is understood ("we expect revenue between $395
million and $405 million"). A figure said another way is missed, not guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from earningsiq.guards import Figure, figures
from earningsiq.ingest import parse_transcript, split_sentences
from earningsiq.metrics import is_forward, mentions
from earningsiq.models import SpeakerTurn, TranscriptMeta

_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_QUARTER = re.compile(r"\bQ([1-4])\b|\b(first|second|third|fourth)[- ]quarter\b", re.IGNORECASE)
_FULL_YEAR = re.compile(r"\b(full[- ](?:fiscal[- ])?year|for the year)\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(20\d\d)\b")
_NEW_RANGE = re.compile(
    r"\b(raising|lowering|narrowing|maintaining|reaffirming|unchanged)\b", re.IGNORECASE
)
_PAST = re.compile(
    r"\b(was|were|had|came|grew|rose|fell|reached|ended|totall?ed|declined|increased|decreased)\b",
    re.IGNORECASE,
)
# Aims without a date, and the old range in "raising to X, up from Y".
_OPEN_ENDED = re.compile(r"\b(long[- ]term|over time|eventually)\b", re.IGNORECASE)
_OLD_RANGE = re.compile(
    r"\b(up from|down from|from our prior|previously|compared)\b", re.IGNORECASE
)
# "earnings of $2.05 to $2.20 per share", "capital spending": said differently, same metric.
_REWORD = [
    (
        re.compile(
            r"\b(?:(adjusted|reported|diluted) )?(?:earnings|EPS)\b(?! per share)"
            r"(?=[^;]{0,60}?\d per (?:diluted )?share)",
            re.IGNORECASE,
        ),
        r"\1 earnings per share",
    ),
    (re.compile(r"\bcapital spending\b", re.IGNORECASE), "capital expenditures"),
]
_PERCENT_METRIC = re.compile(r"margin|rate|churn|retention")
_COUNT_METRICS = frozenset({"headcount"})
# The figure must be stated as the metric's value: "revenue was $1 billion", not
# "the storm took $14 million out of revenue and $10 million out of income".
_STATED = re.compile(
    r"\b(was|were|is|of|at|to|reached|totall?ed|between|came in|will be|be|range)\b|:",
    re.IGNORECASE,
)
_RANGE_LINK = re.compile(r"^\s*(?:and|to|-|–)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Result:
    metric: str
    period: str  # "2026Q3"
    text: str
    figure: Figure
    call: str
    speaker: str
    sentence: str


@dataclass(frozen=True)
class Guidance:
    metric: str
    period: str  # "2026Q4" or "2026FY"
    low: Figure
    high: Figure
    text: str
    call: str
    speaker: str
    sentence: str

    @property
    def midpoint(self) -> float:
        return (self.low[0] + self.high[0]) / 2


@dataclass(frozen=True)
class Outcome:
    guidance: Guidance
    result: Result
    verdict: str  # "above", "within" or "below" the range; not "good" or "bad"

    @property
    def gap(self) -> float:
        """Distance from the midpoint: a share for money, points for percentages."""
        actual, mid = self.result.figure[0], self.guidance.midpoint
        if self.result.figure[1] == "percent":
            return actual - mid
        return actual / mid - 1 if mid else 0.0


def _values(sentence: str) -> list[tuple[str, list[tuple[str, Figure]], str]]:
    """(metric, its figures, the clause) for each metric the sentence gives a value for."""
    for pattern, replacement in _REWORD:
        sentence = pattern.sub(replacement, sentence)
    found = []
    spans = mentions(sentence)
    for i, (_, end, metric) in enumerate(spans):
        stop = spans[i + 1][0] if i + 1 < len(spans) else len(sentence)
        clause = _OLD_RANGE.split(sentence[end:stop], maxsplit=1)[0]
        if metric in _COUNT_METRICS:
            kinds = {"amount"}
        else:
            kinds = {"percent"} if _PERCENT_METRIC.search(metric) else {"$", "€", "£"}
        stated = [f for f in figures(clause) if f[1][1] in kinds]
        if stated and _STATED.search(clause[: clause.find(stated[0][0])]):
            found.append((metric, stated, clause))
    return found


def _spoken_by_management(turn: SpeakerTurn) -> bool:
    role = (turn.role or "").lower()
    return "analyst" not in role and turn.speaker.lower() != "operator"


def _sentences(text: str, meta: TranscriptMeta) -> list[tuple[SpeakerTurn, str]]:
    turns = parse_transcript(text, meta).turns
    return [(t, s) for t in turns if _spoken_by_management(t) for s in split_sentences(t.text)]


def extract_results(text: str, meta: TranscriptMeta) -> list[Result]:
    """Reported metrics of the call's own quarter, first mention of each."""
    found: dict[str, Result] = {}
    for turn, sentence in _sentences(text, meta):
        if sentence.endswith("?") or is_forward(sentence) or _FULL_YEAR.search(sentence):
            continue
        if not _PAST.search(sentence):
            continue
        for metric, stated, _ in _values(sentence):
            raw, figure = stated[0]
            if metric not in found:
                found[metric] = Result(
                    metric, _period(meta), raw, figure, meta.transcript_id, turn.speaker, sentence
                )
    return list(found.values())


def _period(meta: TranscriptMeta) -> str:
    return f"{meta.fiscal_year}Q{meta.fiscal_quarter}"


def _target_period(sentence: str, meta: TranscriptMeta) -> str | None:
    year_named = _YEAR.search(sentence)
    year = int(year_named[1]) if year_named else meta.fiscal_year
    if _FULL_YEAR.search(sentence):
        return f"{year}FY"
    quarter = _QUARTER.search(sentence)
    if quarter is None:
        return None
    number = int(quarter[1]) if quarter[1] else _ORDINALS[quarter[2].lower()]
    if not year_named and number < meta.fiscal_quarter:
        year += 1  # "Q1" on a Q4 call is next year's
    return f"{year}Q{number}"


def extract_guidance(text: str, meta: TranscriptMeta) -> list[Guidance]:
    found = []
    speaking, period = None, None
    for turn, sentence in _sentences(text, meta):
        if turn is not speaking:
            speaking, period = turn, None
        if sentence.endswith("?") or _OPEN_ENDED.search(sentence):
            continue
        forward = is_forward(sentence) or _NEW_RANGE.search(sentence)
        if forward:
            period = _target_period(sentence, meta) or period
        elif _PAST.search(sentence):
            period = None  # back to reporting results
        # Otherwise the outlook continues: "For Q3 we expect ... That gets us to earnings of ..."
        if period is None or period == _period(meta):
            continue
        for metric, stated, clause in _values(sentence):
            low, high, raw = stated[0][1], stated[0][1], stated[0][0]
            if len(stated) > 1:
                first, second = stated[0], stated[1]
                after = clause.find(first[0]) + len(first[0])
                between = clause[after : clause.find(second[0], after)]
                if _RANGE_LINK.match(between) and second[1][1] == first[1][1]:
                    high, raw = second[1], f"{first[0]} to {second[0]}"
            found.append(
                Guidance(metric, period, low, high, raw, meta.transcript_id, turn.speaker, sentence)
            )
    return found


def compare(guidance: list[Guidance], results: list[Result]) -> list[Outcome]:
    """Match each promise with the result for the same metric and period."""
    actual = {(r.metric, r.period): r for r in results}
    outcomes = []
    for g in guidance:
        result = actual.get((g.metric, g.period))
        if result is None or result.figure[1] != g.low[1]:
            continue
        value = result.figure[0]
        verdict = "above" if value > g.high[0] else "below" if value < g.low[0] else "within"
        outcomes.append(Outcome(g, result, verdict))
    return outcomes


def revisions(guidance: list[Guidance]) -> list[tuple[Guidance, Guidance, str]]:
    """Guidance given twice for one metric and period: was it raised, lowered or kept?"""
    latest: dict[tuple[str, str], Guidance] = {}
    changes = []
    for g in guidance:  # in order of the calls
        old = latest.get((g.metric, g.period))
        if old is not None and old.call != g.call:
            change = g.midpoint - old.midpoint
            changes.append(
                (old, g, "raised" if change > 0 else "lowered" if change < 0 else "kept")
            )
        latest[(g.metric, g.period)] = g
    return changes
