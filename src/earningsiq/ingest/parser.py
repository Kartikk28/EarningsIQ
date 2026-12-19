"""Parse raw earnings call transcripts into speaker turns.

Supported speaker formats (one per line):

    Jane Doe -- Chief Executive Officer        (header line, speech follows)
    Jane Doe - CFO                             (header line, speech follows)
    Jane Doe: Thanks everyone for joining...   (inline speech)

Section markers such as "Prepared Remarks" and "Questions and Answers" switch the
section that subsequent turns are tagged with.
"""

from __future__ import annotations

import re

from earningsiq.metrics import metrics_in
from earningsiq.models import Section, SpeakerTurn, Transcript, TranscriptMeta

_QA_MARKERS = re.compile(
    r"^\s*(questions?\s*(and|&)\s*answers?|question[- ]and[- ]answer session|q\s*&\s*a)\s*:?\s*$",
    re.IGNORECASE,
)
_PREPARED_MARKERS = re.compile(
    r"^\s*(prepared remarks|presentation|opening remarks)\s*:?\s*$", re.IGNORECASE
)
# "Name -- Role" or "Name - Role" with nothing else on the line.
_HEADER = re.compile(r"^([A-Z][\w.'\- ]{1,60}?) (?:-{1,2}|–|—) ([A-Za-z][\w,&.'()/\- ]{1,80})$")
# "Name: speech" where Name is 1-5 capitalised words (or "Operator").
# Words must be separated by a space: with an optional one, a long run of capitals can be
# divided in exponentially many ways and a single line can hang the server.
_INLINE = re.compile(r"^([A-Z][\w.'\-]*(?: [A-Z][\w.'\-]*){0,4}): (.+)$")
_MAX_HEADER = 150

_ROLE_HINTS = (
    "officer",
    "president",
    "ceo",
    "cfo",
    "coo",
    "cto",
    "director",
    "analyst",
    "investor relations",
    "chairman",
    "vp",
    "head of",
    "treasurer",
    "operator",
)


_LABEL = re.compile(
    r"\b(guidance|outlook|quarter|highlights?|results?|summary|fiscal|year|note)\b", re.IGNORECASE
)


class TranscriptParseError(ValueError):
    pass


def _looks_like_role(text: str) -> bool:
    lowered = text.lower()
    if any(hint in lowered for hint in _ROLE_HINTS) or "," in text:
        return True
    # A bare firm name: "Sarah Kim -- Westlake Capital"
    words = text.split()
    return len(words) <= 6 and all(w[0].isupper() or w in ("of", "and", "&") for w in words)


def _is_inline_speaker(name: str, known: set[str]) -> bool:
    """ "Jane Roe:" starts a turn. "Guidance:" or "Gross Margin:" is a label in a speech."""
    if name.lower() == "operator" or name in known:
        return True
    return " " in name and not metrics_in(name) and not _LABEL.search(name)


def parse_transcript(raw: str, meta: TranscriptMeta) -> Transcript:
    """Split a transcript into ordered speaker turns.

    Raises TranscriptParseError if no speaker turns can be found, since a
    transcript we can't attribute is not useful for cited answers.
    """
    section = Section.UNKNOWN
    turns: list[SpeakerTurn] = []
    known: set[str] = set()
    speaker: str | None = None
    role: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        text = " ".join(" ".join(buffer).split())
        if speaker and text:
            known.add(speaker)
            turns.append(
                SpeakerTurn(
                    speaker=speaker, role=role, section=section, text=text, index=len(turns)
                )
            )
        buffer = []

    for line in raw.splitlines():
        stripped = " ".join(line.split())
        if not stripped:
            continue

        if _QA_MARKERS.match(stripped):
            flush()
            section = Section.QA
            continue
        if _PREPARED_MARKERS.match(stripped):
            flush()
            section = Section.PREPARED_REMARKS
            continue

        header = _HEADER.match(stripped) if len(stripped) <= _MAX_HEADER else None
        if header and _looks_like_role(header.group(2)):
            flush()
            speaker, role = header.group(1).strip(), header.group(2).strip()
            if section is Section.UNKNOWN:
                section = Section.PREPARED_REMARKS
            continue

        inline = _INLINE.match(stripped)
        if inline and _is_inline_speaker(inline.group(1), known):
            flush()
            speaker = inline.group(1).strip()
            role = "Operator" if speaker.lower() == "operator" else None
            if section is Section.UNKNOWN:
                section = Section.PREPARED_REMARKS
            buffer.append(inline.group(2))
            continue

        buffer.append(stripped)

    flush()

    if not turns:
        raise TranscriptParseError(
            f"No speaker turns found in transcript {meta.transcript_id}; "
            "expected lines like 'Name -- Role' or 'Name: text'."
        )
    return Transcript(meta=meta, turns=turns)
