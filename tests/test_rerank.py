import builtins
import random

import numpy as np
import pytest

from earningsiq.embeddings import HashingEmbedder
from earningsiq.models import Chunk, ScoredChunk, Section
from earningsiq.rerank import FEATURES, LightGBMReranker, build_features, reorder
from earningsiq.retrieval import Retriever
from earningsiq.store import InMemoryStore


def _hit(cid: str, text: str, keyword: float | None = None) -> ScoredChunk:
    chunk = Chunk(cid, "T", "T", 2026, 1, "S", None, Section.UNKNOWN, int(cid[1:]), text)
    return ScoredChunk(chunk, 0.02, keyword_score=keyword)


def _column(name: str, query: str, hits: list[ScoredChunk]) -> list[float]:
    return build_features(query, hits)[:, FEATURES.index(name)].tolist()


def test_features():
    query = "What was gross margin in 2025?"
    hits = [
        _hit("c0", "Gross margin was 46.2% in 2025.", 4.0),
        _hit("c1", "Margin fell.", 1.0),
        _hit("c2", "We opened an office."),
    ]
    assert build_features(query, hits).shape == (3, len(FEATURES))
    assert _column("keyword_rank", query, hits) == [0, 1, 60]
    assert _column("keyword_relative", query, hits) == [1.0, 0.25, 0.0]
    assert _column("year_coverage", query, hits) == [1.0, 0.0, 0.0]
    assert _column("bigram_coverage", query, hits) == [0.5, 0.0, 0.0]
    assert _column("number_share", query, hits) == [0.5, 0.0, 0.0]
    coverage = _column("idf_coverage", query, hits)
    assert coverage[0] == pytest.approx(1.0) and coverage[0] > coverage[1] > coverage[2] == 0
    assert np.isfinite(build_features("", hits)).all()
    assert build_features(query, []).shape == (0, len(FEATURES))


def test_reorder_is_stable_and_keeps_the_fusion_score_scale():
    hits = [_hit(f"c{i}", "x") for i in range(3)]
    out = reorder(hits, [1.0, 9.0, 1.0])
    assert [h.chunk.chunk_id for h in out] == ["c1", "c0", "c2"]
    assert [h.score for h in out] == [1 / 61, 1 / 62, 1 / 63]
    assert hits[0].score == 0.02  # input untouched


class Reverse:
    name = "reverse"

    def __init__(self):
        self.seen = 0

    def rerank(self, query, hits):
        self.seen = len(hits)
        return reorder(hits, range(len(hits)))


def _store(n: int = 80) -> tuple[InMemoryStore, HashingEmbedder]:
    rng, embedder = random.Random(0), HashingEmbedder(64)
    texts = ["margin " + " ".join(rng.choices("a1 b2 c3 d4 e5".split(), k=5)) for _ in range(n)]
    store = InMemoryStore()
    store.add([_hit(f"c{i}", t).chunk for i, t in enumerate(texts)], embedder.embed(texts))
    return store, embedder


def test_retriever_uses_the_reranker_on_a_wider_pool():
    store, embedder = _store()
    reverse = Reverse()
    plain = Retriever(store, embedder, vector_weight=0, candidate_k=50).retrieve("margin", top_k=50)
    got = Retriever(store, embedder, vector_weight=0, reranker=reverse).retrieve("margin", top_k=5)
    assert reverse.seen == 50
    assert [h.chunk.chunk_id for h in got] == [h.chunk.chunk_id for h in plain[::-1][:5]]


def test_zero_weight_skips_that_search():
    store, embedder = _store()
    keyword = Retriever(store, embedder, vector_weight=0).retrieve("margin")
    vector = Retriever(store, embedder, keyword_weight=0).retrieve("margin")
    assert all(h.vector_score is None for h in keyword)
    assert all(h.keyword_score is None for h in vector)


def test_clear_error_without_lightgbm(monkeypatch):
    real = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "lightgbm":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(ImportError, match=r"earningsiq\[rerank\]"):
        LightGBMReranker()


def test_shipped_model_prefers_the_passage_that_answers():
    pytest.importorskip("lightgbm")
    hits = [
        _hit("c0", "We opened an office in Berlin and hired a new team there.", 0.0),
        _hit("c1", "Net revenue: 2015 5829; 2014 5735. Operating costs: 2015 310; 2014 290.", 6.0),
        _hit("c2", "Our strategy is unchanged and we remain focused on customers.", 0.0),
    ]
    model = LightGBMReranker()
    out = model.rerank("what was net revenue in 2015?", hits)
    assert out[0].chunk.chunk_id == "c1"
    assert model.rerank("what was net revenue in 2015?", []) == []


def test_missing_or_foreign_model(tmp_path):
    pytest.importorskip("lightgbm")
    with pytest.raises(FileNotFoundError):
        LightGBMReranker(tmp_path / "none.txt")
