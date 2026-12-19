"""How much of a question does a sentence actually address?

Keyword overlap alone lets "What was net income?" match "Operating income was $39
million". Coverage asks for the share of the question's content words found in the
sentence, counting finance synonyms. Words that the chunk's metadata already
satisfies (speaker, role, ticker, period) are not held against the sentence; a
period the chunk does not match ("fiscal 2023") is.
"""

from __future__ import annotations

from earningsiq.embeddings import tokenize
from earningsiq.lexicon import expand_terms
from earningsiq.models import Chunk

# Words that shape a question without naming a fact.
_FRAMING = frozenset(
    tokenize("total overall many much company happened happen change changed compared get got")
)
_ROLE_ALIASES = {
    "chief executive officer": "ceo",
    "chief financial officer": "cfo",
    "chief operating officer": "coo",
    "chief technology officer": "cto",
}


def metadata_terms(chunk: Chunk) -> set[str]:
    role = (chunk.role or "").lower()
    aliases = " ".join(short for full, short in _ROLE_ALIASES.items() if full in role)
    quarter, year = chunk.fiscal_quarter, chunk.fiscal_year
    return set(
        tokenize(
            f"{chunk.ticker} {chunk.speaker} {role} {aliases} "
            f"q{quarter} {year} fy{year} fiscal quarter year"
        )
    )


def coverage(question: str, sentence: str, chunk: Chunk) -> float:
    """Share of the question's content words the sentence covers, from 0 to 1."""
    wanted = set(tokenize(question)) - _FRAMING - metadata_terms(chunk)
    if not wanted:
        return 1.0
    present = set(tokenize(sentence))
    covered = sum(1 for term in wanted if expand_terms({term}) & present)
    return covered / len(wanted)
