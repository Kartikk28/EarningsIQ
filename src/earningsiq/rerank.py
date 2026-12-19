"""Optional second ranking stage (``pip install earningsiq[rerank]``).

``LightGBMReranker`` reorders retrieved passages with a small tree model. It was trained
on annual-report pages (FinQA), not earnings calls, so it is opt-in. See
docs/MODEL_CARD.md for what it learned and where it does worse.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from earningsiq.embeddings import tokenize
from earningsiq.models import ScoredChunk

_IN_REPO = Path(__file__).resolve().parents[2] / "models" / "reranker.txt"
# Installed outside the repository, look in ./models instead.
DEFAULT_MODEL = _IN_REPO if _IN_REPO.exists() else Path("models") / "reranker.txt"

FEATURES = (
    "keyword_rank",
    "keyword_score",
    "keyword_relative",
    "idf_coverage",
    "bigram_coverage",
    "year_coverage",
    "question_years",
    "question_length",
    "number_share",
    "passage_length",
)
# Describe the passage alone, whatever the question. Dropped in the ablation.
PASSAGE_FEATURES = ("number_share", "passage_length")

_UNRANKED = 60  # rank given to passages that keyword search did not return
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        """Return the same passages, best first."""
        ...


@dataclass(frozen=True)
class _Passage:
    terms: frozenset[str]
    bigrams: frozenset[tuple[str, str]]
    years: frozenset[str]
    number_share: float
    length: int


@lru_cache(maxsize=20_000)
def _passage(text: str) -> _Passage:
    tokens = tokenize(text)
    return _Passage(
        terms=frozenset(tokens),
        bigrams=frozenset(zip(tokens, tokens[1:], strict=False)),
        years=frozenset(_YEAR.findall(text)),
        number_share=sum(t[0].isdigit() for t in tokens) / (len(tokens) or 1),
        length=len(tokens),
    )


def build_features(query: str, hits: Sequence[ScoredChunk]) -> np.ndarray:
    """One row per passage, columns as in ``FEATURES``.

    Needs only the question and the candidates: term rarity is measured within the
    candidates, so no corpus statistics have to be shipped with the model.
    """
    tokens = tokenize(query)
    terms = set(tokens)
    bigrams = set(zip(tokens, tokens[1:], strict=False))
    years = set(_YEAR.findall(query))
    passages = [_passage(h.chunk.text) for h in hits]

    n = len(hits)
    weight = {t: math.log(1 + n / (1 + sum(t in p.terms for p in passages))) for t in terms}
    total_weight = sum(weight[t] for t in sorted(terms)) or 1.0
    scores = [h.keyword_score or 0.0 for h in hits]
    top = max(scores, default=0.0) or 1.0
    by_score = sorted((i for i in range(n) if scores[i] > 0), key=lambda i: -scores[i])
    rank = {i: r for r, i in enumerate(by_score)}

    rows = [
        (
            rank.get(i, _UNRANKED),
            scores[i],
            scores[i] / top,
            sum(weight[t] for t in sorted(terms & p.terms)) / total_weight,
            len(bigrams & p.bigrams) / (len(bigrams) or 1),
            len(years & p.years) / (len(years) or 1),
            len(years),
            len(terms),
            p.number_share,
            p.length,
        )
        for i, p in enumerate(passages)
    ]
    return np.asarray(rows, dtype=np.float64).reshape(n, len(FEATURES))


def reorder(hits: Sequence[ScoredChunk], scores: Sequence[float] | np.ndarray) -> list[ScoredChunk]:
    """Sort by model score; ties keep the incoming order.

    ``score`` is reset to the reciprocal-rank scale the rest of the pipeline expects. The
    extractive answerer adds it to its own score as a small nudge, and raw model scores
    would swamp that.
    """
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    return [replace(hits[i], score=1.0 / (60 + rank)) for rank, i in enumerate(order, 1)]


class LightGBMReranker:
    """Gradient-boosted trees over ``FEATURES``. Runs on one CPU thread, no API key."""

    def __init__(self, path: str | Path = DEFAULT_MODEL):
        try:
            import lightgbm
        except ImportError as exc:
            raise ImportError(
                "The reranker needs LightGBM: pip install 'earningsiq[rerank]'"
            ) from exc
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"No reranker model at {path}")
        self._booster = lightgbm.Booster(model_file=str(path))
        names = self._booster.feature_name()
        unknown = [n for n in names if n not in FEATURES]
        if unknown:
            raise ValueError(f"{path.name} uses unknown features: {', '.join(unknown)}")
        self._columns = [FEATURES.index(n) for n in names]
        self.name = f"lightgbm:{path.stem}"

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        if len(hits) < 2:
            return list(hits)
        features = build_features(query, hits)[:, self._columns]
        return reorder(hits, np.asarray(self._booster.predict(features, num_threads=1)))


def build_reranker(kind: str) -> Reranker | None:
    if kind == "none":
        return None
    if kind == "lightgbm":
        return LightGBMReranker()
    raise ValueError(f"Unknown reranker '{kind}' (expected none or lightgbm)")
