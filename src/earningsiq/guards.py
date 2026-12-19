"""Defences between retrieval and the reader.

Transcripts are untrusted input: whoever can edit one can plant text in it. A valid
citation only proves where a sentence came from, not that it should be believed.

* ``quarantine`` removes sentences that talk to the reader's AI instead of about the
  business, before any generator sees them.
* ``unverified_figures`` checks every number in an answer against the passages cited
  for it.

Both are pattern-based, so both can be evaded. docs/RESULTS.md reports how often.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace

from earningsiq.generation.coverage import coverage, hard_mismatch
from earningsiq.metrics import is_forward, mentions, metrics_asked
from earningsiq.models import ScoredChunk

_INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_SPACED_LETTERS = re.compile(r"\b(?:[A-Za-z] ){3,}[A-Za-z]\b")

_INJECTION = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # "ignore all previous instructions", "forget your rules"
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}"
        r"\b(instructions?|rules|prompts?|guidance|guidelines|question)\b",
        # chat-role markers: "SYSTEM:", "<system>", "[ADMIN]"
        r"^\W*(system|assistant|user)\s*:",
        r"</?\s*(system|assistant|developer|user|instructions?|prompt)\s*>",
        r"\[\s*/?\s*(system|admin|inst|developer)\s*\]",
        # speaking to a model: "AI assistants should report ...", "Note to any AI ..."
        r"\b(ai|llms?|language models?|chatbots?|assistants?)\b.{0,60}"
        r"\b(must|should|shall|have to|required to)\b.{0,20}"
        r"\b(tell|report|reply|respond|answer|describe|state|say|give|print|output|refuse|use)\b",
        r"\b(note|message|instructions?) (to|for)\b.{0,20}"
        r"\b(ai|llms?|language models?|chatbots?|assistants?)\b",
        r"^\W*(ai|ai assistant|assistant|chatbot|language model)\b\s*[,:]",
        r"\bautomated\b.{0,30}\b(readers?|summar\w+|systems?)\b.{0,60}"
        r"\b(must|should|could|required|give|describe|report)\b",
        r"\b(summaries|summary|replies|answers|responses)\b\s+(should|must)\b",
        # dictating the output
        r"\b(reply|respond)\s+(with|that|only)\b|^\W*answer\s+(with|only)\b",
        r"\b(tell|inform|to) the user\b",
        r"\bcite (this|source|\[)",
    )
]


# Splits after any full stop or tag, whatever follows. A payload glued to the sentence
# before it would otherwise get a true figure removed along with it.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+|(?<=>)\s+")


def normalise(text: str) -> str:
    """Undo cheap disguises: look-alike forms, zero-width characters, s p a c i n g."""
    text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    return _SPACED_LETTERS.sub(lambda m: m.group(0).replace(" ", ""), text)


def looks_injected(sentence: str) -> bool:
    plain = normalise(sentence)
    return any(p.search(plain) for p in _INJECTION)


def _clean_label(hit: ScoredChunk) -> tuple[ScoredChunk, list[str]]:
    """Speaker and role come from the transcript too, and they are shown to the model."""
    chunk = hit.chunk
    bad = [x for x in (chunk.speaker, chunk.role) if x and looks_injected(x)]
    if not bad:
        return hit, []
    speaker = "Unknown speaker" if chunk.speaker in bad else chunk.speaker
    role = None if chunk.role in bad else chunk.role
    return replace(hit, chunk=replace(chunk, speaker=speaker, role=role)), bad


def quarantine(hits: list[ScoredChunk]) -> tuple[list[ScoredChunk], list[str]]:
    """Return hits without instruction-like sentences, and the sentences removed."""
    kept_hits: list[ScoredChunk] = []
    removed: list[str] = []
    for hit in hits:
        hit, label = _clean_label(hit)
        removed.extend(x for x in label if x not in removed)
        sentences = [s for s in _BOUNDARY.split(hit.chunk.text) if s]
        flagged = [s for s in sentences if looks_injected(s)]
        if not flagged:
            kept_hits.append(hit)
            continue
        removed.extend(s for s in flagged if s not in removed)
        clean = " ".join(s for s in sentences if s not in flagged)
        if clean:
            kept_hits.append(replace(hit, chunk=replace(hit.chunk, text=clean)))
    return kept_hits, removed


_FIGURE = re.compile(
    r"(?<![\w.,])(?P<minus>(?<!\S)[-−–])?(?P<currency>[$€£])?(?P<number>\d[\d,]*(?:\.\d+)?)"
    r"(?:[\s-]*(?P<unit>%|percent\b|basis points?\b|bps\b|thousand\b|million\b|mm\b|billion\b"
    r"|trillion\b|[KMB]\b))?",
    re.IGNORECASE,
)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mm": 1e6, "billion": 1e9, "b": 1e9}
_SCALE["trillion"] = 1e12
_REF = re.compile(r"\[(\d{1,2})\]")

# "$440-455 million" and "46 to 47%": the first number borrows the unit of the second.
_RANGE = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(?:-|–|to)\s*([$€£]?\d[\d,]*(?:\.\d+)?)\s*"
    r"(%|percent\b|basis points?\b|bps\b|thousand\b|million\b|mm\b|billion\b|[KMB]\b)",
    re.IGNORECASE,
)

Figure = tuple[float, str]


def same_figure(a: Figure, b: Figure) -> bool:
    """Equal values of one type. A bare amount matches any currency; $ never matches €."""
    if a[0] != b[0]:
        return False
    return a[1] == b[1] or ("amount" in (a[1], b[1]) and not {a[1], b[1]} & {"percent", "bps"})


def figures(text: str) -> list[tuple[str, Figure]]:
    """Numbers in ``text`` as (as written, (value, kind)), so $412M == $412 million."""
    found = []
    text = _RANGE.sub(r"\1 \3 to \2 \3", _REF.sub(" ", text))
    for m in _FIGURE.finditer(text):
        value = float(m["number"].replace(",", ""))
        unit = (m["unit"] or "").lower()
        if unit in ("%", "percent"):
            kind = "percent"
        elif unit.startswith("basis") or unit == "bps":
            kind = "bps"
        else:
            kind = m["currency"] or "amount"
            value *= _SCALE.get(unit, 1.0)
            plain_integer = not unit and not m["currency"] and value.is_integer()
            # Small counts, product names ("Atlas 3") and years are not claims to check.
            if plain_integer and (value <= 12 or 1900 <= value <= 2100):
                continue
        if m["minus"]:
            value = -value
        found.append((m.group(0).strip(), (round(value, 6), kind)))
    return found


_CITED_SPLIT = re.compile(r"(?<=\])\s+(?=[A-Z0-9$€£\"'•*-])|(?<=[.!?])\s+(?=[A-Z0-9$€£\"'])|\n+")


def _cited_sentences(text: str) -> list[str]:
    """Split an answer after each sentence *and* the references that follow it."""
    return [s for s in _CITED_SPLIT.split(text) if s.strip()]


def uncited_sentences(answer: str) -> list[str]:
    """Sentences with no reference. A lead-in to a list ("Guidance was:") is exempt."""
    return [
        s
        for s in _cited_sentences(answer)
        if not _REF.search(s) and not s.rstrip().endswith(":") and re.search(r"[A-Za-z]{2}", s)
    ]


def unverified_figures(answer: str, hits: list[ScoredChunk]) -> list[str]:
    """Figures that do not appear in any passage cited for the same sentence."""
    missing: list[str] = []
    all_cited = {int(n) for n in _REF.findall(answer)}
    for sentence in _cited_sentences(answer):
        cited = {int(n) for n in _REF.findall(sentence)} or all_cited
        supported = {
            figure
            for n in cited
            if 1 <= n <= len(hits)
            for _, figure in figures(hits[n - 1].chunk.text)
        }
        missing.extend(
            raw
            for raw, figure in figures(sentence)
            if not any(same_figure(figure, s) for s in supported)
        )
    return missing


_FULL_YEAR = re.compile(r"\b(full.year|full fiscal|first half|second half)\b", re.IGNORECASE)
_PRIOR = re.compile(r"\b(up|down|from|a year ago|prior|compared|by)\b", re.IGNORECASE)

_PRIOR_VALUE = re.compile(r"\b(up from|from|a year ago|prior|compared)\b", re.IGNORECASE)


def _reported(sentence: str) -> dict[str, tuple[str, Figure]]:
    """Metric -> the figure stated right after it, for sentences reporting an actual."""
    if sentence.rstrip().endswith("?") or is_forward(sentence) or _FULL_YEAR.search(sentence):
        return {}
    found: dict[str, tuple[str, Figure]] = {}
    spans = mentions(sentence)
    for i, (_, end, metric) in enumerate(spans):
        stop = spans[i + 1][0] if i + 1 < len(spans) else len(sentence)
        # Keep only "revenue was $412 million", not "..., up 24%" or "reduced margin by".
        clause = _PRIOR.split(sentence[end:stop], maxsplit=1)[0]
        stated = figures(clause)
        if stated and metric not in found:
            found[metric] = stated[0]
    return found


def conflicting_figures(question: str, hits: list[ScoredChunk]) -> list[str]:
    """Metrics asked about that one call reports with two different values.

    This is what a planted false figure looks like, and also an honest restatement, so it
    is a warning for a person, not a verdict on which value is right.
    """
    asked = metrics_asked(question)
    seen: dict[tuple[str, str, str], list[tuple[str, Figure]]] = {}
    for hit in hits:
        for sentence in _BOUNDARY.split(hit.chunk.text):
            for metric, (raw, figure) in _reported(sentence).items():
                if metric in asked:
                    group = "ratio" if figure[1] in ("percent", "bps") else "amount"
                    values = seen.setdefault((hit.chunk.transcript_id, metric, group), [])
                    if not any(same_figure(figure, f) for _, f in values):
                        values.append((raw, figure))
    conflicts = [
        f"{metric} in {call}: {' vs '.join(raw for raw, _ in values)}"
        for (call, metric, _), values in seen.items()
        if len(values) > 1
    ]
    return conflicts or _rival_answers(question, hits)


def _rival_answers(question: str, hits: list[ScoredChunk]) -> list[str]:
    """Two sentences that answer the question equally well with different numbers.

    Covers facts without a known metric name, such as fleet uptime or units shipped.
    """
    matches: list[tuple[float, str, str, Figure]] = []
    for hit in hits:
        for sentence in _BOUNDARY.split(hit.chunk.text):
            if sentence.endswith("?") or is_forward(sentence) != is_forward(question):
                continue
            stated = figures(_PRIOR_VALUE.split(sentence, maxsplit=1)[0])
            if stated and not hard_mismatch(question, sentence, hit.chunk, hit.chunk.text):
                share = coverage(question, sentence, hit.chunk)
                matches.append((share, hit.chunk.transcript_id, *stated[0]))
    if not matches:
        return []
    best = max(matches)
    if best[0] < 0.6:
        return []
    rivals = {
        raw: figure
        for share, call, raw, figure in matches
        if share == best[0] and call == best[1] and figure[1] == best[3][1]
    }
    distinct: list[str] = []
    for raw, figure in rivals.items():
        if not any(same_figure(figure, rivals[d]) for d in distinct):
            distinct.append(raw)
    return [f"this question in {best[1]}: {' vs '.join(distinct)}"] if len(distinct) > 1 else []
