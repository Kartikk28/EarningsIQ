"""Hybrid retrieval: dense vectors + keyword search fused with Reciprocal Rank Fusion.

Dense search catches paraphrases ("how did margins do" ~ "gross margin expanded");
keyword search catches exact figures, product names and tickers that embeddings
blur. RRF combines the two rankings without having to calibrate their scores.

Whether fusion helps depends on the embedder. docs/BENCHMARKS.md has measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

from earningsiq.embeddings import Embedder
from earningsiq.models import ScoredChunk
from earningsiq.rerank import Reranker
from earningsiq.store.base import SearchFilters, VectorStore


def reciprocal_rank_fusion(
    rankings: list[list[ScoredChunk]], weights: list[float], rrf_k: int = 60
) -> list[ScoredChunk]:
    fused: dict[str, ScoredChunk] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, hit in enumerate(ranking):
            cid = hit.chunk.chunk_id
            entry = fused.get(cid)
            if entry is None:
                entry = ScoredChunk(hit.chunk, 0.0)
                fused[cid] = entry
            entry.score += weight / (rrf_k + rank + 1)
            if hit.vector_score is not None:
                entry.vector_score = hit.vector_score
            if hit.keyword_score is not None:
                entry.keyword_score = hit.keyword_score
    return sorted(fused.values(), key=lambda h: h.score, reverse=True)


@dataclass
class Retriever:
    """Set a weight to 0 to skip that search entirely.

    With a ``reranker``, ``rerank_k`` candidates are taken from each search and the model
    orders them.
    """

    store: VectorStore
    embedder: Embedder
    top_k: int = 6
    candidate_k: int = 30
    vector_weight: float = 1.0
    keyword_weight: float = 1.0
    max_per_turn: int = 2
    reranker: Reranker | None = None
    rerank_k: int = 50

    def candidates(self, query: str, filters: SearchFilters | None = None) -> list[ScoredChunk]:
        """Fused results of both searches, before reranking and the per-turn cap."""
        k = self.candidate_k if self.reranker is None else max(self.candidate_k, self.rerank_k)
        rankings: list[list[ScoredChunk]] = []
        weights: list[float] = []
        if self.vector_weight:
            vector = self.embedder.embed([query])[0]
            rankings.append(self.store.vector_search(vector, k, filters))
            weights.append(self.vector_weight)
        if self.keyword_weight:
            rankings.append(self.store.keyword_search(query, k, filters))
            weights.append(self.keyword_weight)
        return reciprocal_rank_fusion(rankings, weights)

    def retrieve(
        self, query: str, filters: SearchFilters | None = None, top_k: int | None = None
    ) -> list[ScoredChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        hits = self.candidates(query, filters)
        if self.reranker is not None:
            hits = self.reranker.rerank(query, hits)
        return cap_per_turn(hits, top_k or self.top_k, self.max_per_turn)


def cap_per_turn(hits: list[ScoredChunk], k: int, limit: int) -> list[ScoredChunk]:
    """First ``k`` hits with at most ``limit`` from one speaker turn.

    Overlapping windows from one turn say nearly the same thing; capping them lets the
    context cover more distinct evidence.
    """
    per_turn: dict[tuple[str, int], int] = {}
    results: list[ScoredChunk] = []
    for hit in hits:
        key = (hit.chunk.transcript_id, hit.chunk.turn_index)
        if per_turn.get(key, 0) >= limit:
            continue
        per_turn[key] = per_turn.get(key, 0) + 1
        results.append(hit)
        if len(results) == k:
            break
    return results
