"""Flag real figures that are attached to the wrong thing.

``guards.unverified_figures`` asks whether a number appears in the cited passage. This
asks the next question: does another number of the same type in that passage fit the
sentence better? "Operating income was $412 million" passes the first check if the
passage gives revenue of $412 million, and should fail this one.

The model is trained locally by ``scripts/train_verifier.py``; docs/VERIFIER.md explains
why no trained weights are in the repository, and how often the check is wrong.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from earningsiq.guards import _REF, _cited_sentences
from earningsiq.models import ScoredChunk
from earningsiq.verify.features import (
    FEATURES,
    FigureSpan,
    Idf,
    Matrix,
    figure_features,
    find_figures,
)

FORMAT = 1
Scorer = Callable[[Matrix], NDArray[np.float64]]


def same_type_candidates(
    claimed: FigureSpan, in_claim: list[FigureSpan], in_passage: list[FigureSpan]
) -> tuple[list[int], list[int]]:
    """Indices of (mentions of the claimed figure, rivals) in the passage.

    A rival has the type of the mention and is not another figure of the same claim: in
    "between $440 million and $455 million" the two ends do not compete.
    """
    mentions = [i for i, f in enumerate(in_passage) if f.equals(claimed)]
    kinds = {in_passage[i].kind for i in mentions}
    rivals = [
        i
        for i, f in enumerate(in_passage)
        if f.kind in kinds and not any(f.equals(c) for c in in_claim)
    ]
    return mentions, rivals


class FigureVerifier:
    """Scores every candidate figure in a passage against a claim with the number masked."""

    def __init__(self, score: Scorer, idf: Idf, threshold: float):
        self._score = score
        self._idf = idf
        self.threshold = threshold

    @classmethod
    def load(cls, path: str | Path, operating_point: str = "strict") -> FigureVerifier:
        """Load a model file written by ``scripts/train_verifier.py``.

        ``operating_point`` is "strict" (fewer false alarms) or "loose" (more catches).
        """
        try:
            import lightgbm
        except ImportError as e:
            raise RuntimeError('FigureVerifier needs: pip install "earningsiq[verify]"') from e
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT or tuple(data.get("features", ())) != FEATURES:
            raise ValueError(f"{path} was made by another version; run scripts/train_verifier.py")
        if operating_point not in data["thresholds"]:
            raise ValueError(f"operating_point must be one of {sorted(data['thresholds'])}")
        booster = lightgbm.Booster(model_str=data["booster"])

        def score(rows: Matrix) -> NDArray[np.float64]:
            return np.asarray(booster.predict(rows, num_threads=1), dtype=np.float64)

        idf = Idf(data["idf"]["weights"], data["idf"]["default"])
        return cls(score, idf, data["thresholds"][operating_point])

    def margin(self, claim: str, claimed: FigureSpan, passage: str) -> float | None:
        """How much better the claimed figure fits than its best rival; negative is worse.

        None if the passage lacks the figure or has no rival of the same type.
        """
        found = find_figures(passage)
        mentions, rivals = same_type_candidates(claimed, find_figures(claim), found)
        if not mentions or not rivals:
            return None
        mask = (claimed.start, claimed.end)
        scores = self._score(figure_features(claim, mask, passage, found, self._idf))
        return float(max(scores[i] for i in mentions) - max(scores[i] for i in rivals))

    def misattributed_figures(self, answer: str, hits: list[ScoredChunk]) -> list[str]:
        """Figures, as written, that fit their sentence worse than a rival does.

        Figures missing from every cited passage are left to ``unverified_figures``. With
        several citations, one passage that supports the figure is enough.
        """
        flagged: list[str] = []
        all_cited = {int(n) for n in _REF.findall(answer)}
        for sentence in _cited_sentences(answer):
            cited = {int(n) for n in _REF.findall(sentence)} or all_cited
            claim = _REF.sub(" ", sentence)
            passages = [hits[n - 1].chunk.text for n in sorted(cited) if 1 <= n <= len(hits)]
            for figure in find_figures(claim):
                containing = [p for p in passages if any(f.equals(figure) for f in find_figures(p))]
                found = [self.margin(claim, figure, p) for p in containing]
                if found and all(m is not None and m < self.threshold for m in found):
                    flagged.append(figure.raw)
        return flagged


def build_verifier(path: str | None) -> FigureVerifier | None:
    """None when no path is set. A path that does not exist is an error, not a silent skip."""
    return FigureVerifier.load(path) if path else None
