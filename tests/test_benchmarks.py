"""Benchmark logic with fake data and fake models. Nothing here downloads or calls an API."""

import json

import numpy as np
import pytest

from benchmarks import hf, llm
from benchmarks.finqa import Corpus, score
from earningsiq.embeddings import HashingEmbedder
from earningsiq.generation import NOT_FOUND
from earningsiq.retrieval import Retriever
from earningsiq.store import InMemoryStore


def _record(page: int, question: str, gold: list[str]) -> dict:
    return {
        "id": f"ETR/2016/page_{page}.pdf-1",
        "filename": f"ETR/2016/page_{page}.pdf",
        "pre_text": [f"net revenue rose on page {page} .", "."],
        "table": [["", "2015", "2014"], ["net revenue", f"{page}829", "5735"]],
        "post_text": ["the storm cost more than planned ."],
        "qa": {"question": question, "gold_inds": {g: "" for g in gold}},
    }


@pytest.fixture
def corpus(tmp_path) -> Corpus:
    records = [
        _record(1, "what was net revenue in 2015?", ["table_1"]),
        _record(2, "did the storm cost more than planned?", ["text_2", "text_1"]),
        _record(3, "label on a blank line", ["text_1"]),
    ]
    (tmp_path / "test.json").write_text(json.dumps(records))
    return Corpus(["test"], tmp_path)


@pytest.fixture
def retriever(corpus) -> Retriever:
    store, embedder = InMemoryStore(), HashingEmbedder(64)
    store.add(corpus.chunks, embedder.embed([c.text for c in corpus.chunks]))
    return Retriever(store, embedder)


def test_gold_evidence_maps_to_chunks(corpus):
    questions = corpus.questions("test")
    assert [q.id for q in questions] == ["ETR/2016/page_1.pdf-1", "ETR/2016/page_2.pdf-1"]
    assert questions[0].gold == (frozenset({"ETR/2016/page_1.pdf:1:0"}),)
    assert len(questions[1].gold) == 1  # the label on a blank line is ignored
    texts = {c.chunk_id: c.text for c in corpus.chunks}
    assert "net revenue: 2015 1829; 2014 5735." in texts["ETR/2016/page_1.pdf:1:0"]


def test_missing_data_says_how_to_get_it(tmp_path):
    with pytest.raises(SystemExit, match="fetch_finqa"):
        Corpus(["test"], tmp_path)


def test_score():
    s = score(["a", "b", "c"], [frozenset({"b"}), frozenset({"z"})])
    assert (s["R@1"], s["R@5"], s["MRR"]) == (0.0, 0.5, 0.5)
    assert score([], [frozenset({"b"})])["MRR"] == 0.0


class FakeClient:
    def __init__(self, text: str, tokens: tuple[int, int] = (1000, 100), fail_at: int = 99):
        self.text, self.tokens, self.fail_at, self.calls = text, tokens, fail_at, 0

    def complete(self, system, user, max_tokens):
        self.calls += 1
        if self.calls >= self.fail_at:
            raise TimeoutError
        return llm.Reply(self.text, *self.tokens, truncated=False)


def test_llm_stops_before_passing_the_spending_limit(corpus, retriever):
    questions = corpus.questions("test") * 50
    client = FakeClient("Revenue was $1,829. [1]", tokens=(1000, 300))
    budget = llm.Budget(max_usd=0.05, input_price=3, output_price=15)
    report = llm.run_llm(client, retriever, questions, budget, max_tokens=300)
    assert report["stopped"] == "spending limit"
    assert 0 < report["answered"] == client.calls < len(questions)
    assert budget.spent <= 0.05
    assert report["estimated_usd"] == pytest.approx(client.calls * 0.0075, abs=1e-4)


def test_llm_makes_no_request_it_cannot_afford(corpus, retriever):
    client = FakeClient("x")
    budget = llm.Budget(max_usd=0.0001, input_price=3, output_price=15)
    report = llm.run_llm(client, retriever, corpus.questions("test"), budget, 300)
    assert client.calls == 0 and report["answered"] == 0


def test_llm_keeps_paid_results_when_a_request_fails(corpus, retriever):
    client = FakeClient("Yes. [1]", fail_at=2)
    budget = llm.Budget(5, 3, 15)
    report = llm.run_llm(client, retriever, corpus.questions("test"), budget, 300)
    assert report["stopped"] == "error: TimeoutError" and report["answered"] == 1


@pytest.mark.parametrize("bad", [(0, 1, 1), (1, 0, 1), (1, 1, -1), (float("nan"), 1, 1)])
def test_budget_needs_real_prices(bad):
    with pytest.raises(ValueError):
        llm.Budget(*bad)


def test_citation_scoring(corpus, retriever):
    q = corpus.questions("test")[0]
    hits = retriever.retrieve(q.text, q.filters)
    gold = next(i for i, h in enumerate(hits, 1) if h.chunk.chunk_id in q.gold[0])
    other = next(i for i in range(1, len(hits) + 1) if i != gold)

    def scored(text):
        return llm.score_reply(q, hits, llm.Reply(text, 1, 1, False))

    right, mixed = scored(f"It was 1829. [{gold}]"), scored(f"It was 1829. [{gold}][{other}]")
    assert (right["precision"], right["recall"]) == (1.0, 1.0)
    assert (mixed["precision"], mixed["recall"]) == (0.5, 1.0)
    refused = scored(NOT_FOUND)
    assert refused["refused"] and refused["precision"] is None and refused["recall"] == 0.0
    assert scored("It was 1829.")["precision"] is None


class FakeSentenceModel:
    def __init__(self):
        self.seen: list[str] = []

    def get_sentence_embedding_dimension(self):
        return 64

    def encode(self, texts, **_):
        self.seen += texts
        return HashingEmbedder(64).embed([t.replace(hf.BGE_QUERY_PREFIX, "") for t in texts])


class FakeCrossEncoder:
    def predict(self, pairs, **_):
        return np.array([[float("2015" in text)] for _, text in pairs])


def test_hf_benchmark_runs_every_system_and_prefixes_questions_only(corpus):
    model = FakeSentenceModel()
    embedder = hf.SentenceTransformerEmbedder(model, "fake", hf.BGE_QUERY_PREFIX)
    cross = hf.CrossEncoderReranker(FakeCrossEncoder(), "fake-cross")
    report = hf.benchmark(corpus, corpus.questions("test"), embedder, cross, rerank_k=20)
    assert len(report["open"]) == len(report["filtered"]) == 5
    passages = model.seen[: len(corpus.chunks)]
    assert not any(t.startswith(hf.BGE_QUERY_PREFIX) for t in passages)
    assert all(t.startswith(hf.BGE_QUERY_PREFIX) for t in model.seen[len(passages) :])


def test_cross_encoder_puts_the_best_score_first(corpus, retriever):
    q = corpus.questions("test")[0]
    cross = hf.CrossEncoderReranker(FakeCrossEncoder(), "fake-cross")
    assert "2015" in cross.rerank(q.text, retriever.candidates(q.text))[0].chunk.text
