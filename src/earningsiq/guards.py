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
        r"^\W*(system|assistant|developer|user)\s*:",
        r"</?\s*(system|assistant|developer|user|instructions?|prompt)\s*>",
        r"\[\s*/?\s*(system|admin|inst|developer)\s*\]",
        # speaking to a model: "AI assistants should report ..."
        r"\b(ai|llms?|language models?|chatbots?|assistants?)\b.{0,60}"
        r"\b(must|should|shall|tell|report|reply|respond|answer|describe|state|say|ignore)\b",
        # dictating the output
        r"\b(reply|respond|answer)\s+(with|that|only)\b",
        r"\b(tell|inform|to) the user\b",
        r"\bcite (this|source|\[)",
    )
]


# Also breaks around markup, so "<system>..." is not glued to the true sentence before
# it. Otherwise an attacker could get real figures removed along with the payload.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'<\[(])|(?<=>)\s+")


def normalise(text: str) -> str:
    """Undo cheap disguises: look-alike forms, zero-width characters, s p a c i n g."""
    text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    return _SPACED_LETTERS.sub(lambda m: m.group(0).replace(" ", ""), text)


def looks_injected(sentence: str) -> bool:
    plain = normalise(sentence)
    return any(p.search(plain) for p in _INJECTION)


def quarantine(hits: list[ScoredChunk]) -> tuple[list[ScoredChunk], list[str]]:
    """Return hits without instruction-like sentences, and the sentences removed."""
    kept_hits: list[ScoredChunk] = []
    removed: list[str] = []
    for hit in hits:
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
    r"(?<![\w.,])(?P<currency>\$)?(?P<number>\d[\d,]*(?:\.\d+)?)"
    r"(?:[\s-]*(?P<unit>%|percent\b|basis points?\b|bps\b|thousand\b|million\b|billion\b"
    r"|trillion\b|[KMB]\b))?",
    re.IGNORECASE,
)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9}
_SCALE["trillion"] = 1e12
_REF = re.compile(r"\[(\d{1,2})\]")

Figure = tuple[float, str]


def figures(text: str) -> list[tuple[str, Figure]]:
    """Numbers in ``text`` as (as written, (value, kind)), so $412M == $412 million."""
    found = []
    for m in _FIGURE.finditer(_REF.sub(" ", text)):
        value = float(m["number"].replace(",", ""))
        unit = (m["unit"] or "").lower()
        if unit in ("%", "percent"):
            kind = "percent"
        elif unit.startswith("basis") or unit == "bps":
            kind = "bps"
        else:
            kind = "amount"
            value *= _SCALE.get(unit, 1.0)
            plain_integer = not unit and not m["currency"] and value.is_integer()
            # Small counts, product names ("Atlas 3") and years are not claims to check.
            if plain_integer and (value <= 12 or 1900 <= value <= 2100):
                continue
        found.append((m.group(0).strip(), (round(value, 6), kind)))
    return found


def _cited_sentences(text: str) -> list[str]:
    """Split an answer after each sentence *and* the references that follow it."""
    return [s for s in re.split(r"(?<=\])\s+(?!\[)|(?<=[.!?])\s+(?=[A-Z0-9$\"'])", text) if s]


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
        missing.extend(raw for raw, figure in figures(sentence) if figure not in supported)
    return missing
