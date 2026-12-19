"""Does a sentence answer the question, answer it loosely, or talk about something else?

Word overlap cannot tell a paraphrase ("quicker" for "faster") from a missing topic
("layoffs"): both are words the call never uses. So there are three outcomes, not two.

* A *hard* mismatch is refused: a metric, a company or place, or a period that the
  question names and the evidence does not have.
* Otherwise, low coverage gives an answer marked as a loose match, with the words that
  were not found, so the reader can judge.
* High coverage is a normal answer.
"""

from __future__ import annotations

import re

from earningsiq.embeddings import tokenize
from earningsiq.lexicon import expand_terms
from earningsiq.metrics import metrics_asked, metrics_in
from earningsiq.models import Chunk

# Words that shape a question without naming a fact.
_FRAMING = frozenset(
    tokenize(
        "total overall many much company happened happen change changed compared get got me my "
        "any some please give given gave hey look looks like think thinks say says tell told "
        "just also back out off up down over into than then here there where whats hows "
        "number amount size figure level long far often quickly badly roughly about around "
        "because during before after again new old same last latest current currently still "
        "end ended call quarter year fiscal period term terms way wise come came go goes going "
        "make made spend spent money pull earlier "
        "do done take put set see seen been being had has having was not no so if "
        "only even ever more most less least very really quite bit lot s t re ve ll d m e i"
    )
)
_ROLE_ALIASES = {
    "chief executive officer": "ceo",
    "chief financial officer": "cfo",
    "chief operating officer": "coo",
    "chief technology officer": "cto",
}
_PERIOD = re.compile(r"\b(q[1-4]|20\d\d)\b", re.IGNORECASE)
_NAME = re.compile(r"(?<![.?!:] )(?<!^)\b[A-Z][a-z]{2,}\b")


def metadata_terms(chunk: Chunk) -> set[str]:
    role = (chunk.role or "").lower()
    aliases = " ".join(short for full, short in _ROLE_ALIASES.items() if full in role)
    return set(
        tokenize(
            f"{chunk.ticker} {chunk.speaker} {role} {aliases} "
            f"q{chunk.fiscal_quarter} {chunk.fiscal_year}"
        )
    )


def content_terms(question: str, chunk: Chunk) -> set[str]:
    return set(tokenize(question)) - _FRAMING - metadata_terms(chunk)


def missing_terms(question: str, sentence: str, chunk: Chunk) -> set[str]:
    """Content words of the question that the sentence does not have, even as synonyms."""
    present = set(tokenize(sentence))
    return {t for t in content_terms(question, chunk) if not expand_terms({t}) & present}


def coverage(question: str, sentence: str, chunk: Chunk) -> float:
    """Share of the question's content words the sentence covers, from 0 to 1."""
    wanted = content_terms(question, chunk)
    return 1 - len(missing_terms(question, sentence, chunk)) / len(wanted) if wanted else 1.0


def hard_mismatch(question: str, sentence: str, chunk: Chunk, corpus: str) -> bool:
    """The question names something specific that this evidence is not about.

    ``corpus`` is all retrieved text with its speakers: a name found nowhere in it
    ("Tesla", "Japan") means that the calls do not cover it.
    """
    asked = metrics_asked(question)
    if asked and not asked & metrics_in(sentence):
        return True  # "annual recurring revenue" does not answer "revenue"
    own = {f"q{chunk.fiscal_quarter}", str(chunk.fiscal_year)}
    periods = {p.lower() for p in _PERIOD.findall(question)}
    if periods - own - {p.lower() for p in _PERIOD.findall(sentence)}:
        return True
    lowered = corpus.lower()
    return any(name.lower() not in lowered for name in _NAME.findall(question))
