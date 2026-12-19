"""Hugging Face models on the FinQA retrieval benchmark. CPU only, no API key.

    pip install -e . sentence-transformers
    python -m benchmarks.hf --questions 200

Written without access to huggingface.co: the logic is tested with fakes, but it has not
been run against a real model. FinQA is annual-report pages, not earnings calls.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.finqa import Corpus, Question, interval
from benchmarks.retrieval import SCOPES, run
from earningsiq.embeddings import HashingEmbedder
from earningsiq.models import ScoredChunk
from earningsiq.rerank import reorder
from earningsiq.retrieval import Retriever
from earningsiq.store import InMemoryStore

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbedder:
    """BGE models want an instruction before the question but not before the passages.

    The store is filled through ``embed_passages``; the retriever calls ``embed`` for questions.
    """

    def __init__(self, model: Any, name: str, query_prefix: str = ""):
        self._model, self.name, self.query_prefix = model, name, query_prefix
        self.dim = int(model.get_sentence_embedding_dimension())

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32).reshape(len(texts), self.dim)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts])

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)


class CrossEncoderReranker:
    def __init__(self, model: Any, name: str):
        self._model, self.name = model, name

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        if len(hits) < 2:
            return list(hits)
        pairs = [(query, h.chunk.text) for h in hits]
        scores = self._model.predict(pairs, batch_size=32, show_progress_bar=False)
        return reorder(hits, np.asarray(scores, dtype=float).reshape(-1))


def benchmark(
    corpus: Corpus,
    questions: list[Question],
    embedder: SentenceTransformerEmbedder,
    cross_encoder: CrossEncoderReranker | None,
    rerank_k: int,
) -> dict[str, Any]:
    texts = [c.text for c in corpus.chunks]
    started = time.perf_counter()
    store = InMemoryStore()
    store.add(corpus.chunks, embedder.embed_passages(texts))
    embed_seconds = time.perf_counter() - started
    hashed, hashing = InMemoryStore(), HashingEmbedder(512)
    hashed.add(corpus.chunks, hashing.embed(texts))
    systems = {
        "bm25": Retriever(hashed, hashing, vector_weight=0),
        "hybrid, hashing": Retriever(hashed, hashing),
        f"dense {embedder.name}": Retriever(store, embedder, keyword_weight=0),
        f"hybrid, {embedder.name}": Retriever(store, embedder),
    }
    if cross_encoder is not None:
        systems[f"hybrid, {embedder.name} + {cross_encoder.name}"] = Retriever(
            store, embedder, candidate_k=rerank_k, reranker=cross_encoder, rerank_k=rerank_k
        )
    report: dict[str, Any] = {
        "data": "FinQA: annual-report pages, not earnings calls",
        "chunks": len(texts),
        "questions": len(questions),
        "passage_embedding_s": round(embed_seconds, 1),
    }
    for scope in SCOPES:
        report[scope] = {}
        for name, retriever in systems.items():
            started = time.perf_counter()
            scores = run(retriever, questions, scope)
            report[scope][name] = {
                **{m: interval(v) for m, v in scores.items()},
                "ms_per_question": round(
                    1000 * (time.perf_counter() - started) / len(questions), 1
                ),
            }
            print(scope, name, report[scope][name], flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--cross-encoder", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--questions", type=int, default=200, help="0 means all 1,147")
    parser.add_argument("--rerank-k", type=int, default=20)
    parser.add_argument(
        "--corpus",
        choices=["test", "all"],
        default="test",
        help="test = pages of the test split only (faster, easier); all = every page",
    )
    parser.add_argument("--out", type=Path, default=Path("bench-results/hf.json"))
    args = parser.parse_args()

    from sentence_transformers import CrossEncoder, SentenceTransformer

    corpus = Corpus(["test"] if args.corpus == "test" else ("train", "dev", "test"))
    questions = corpus.questions("test")
    if 0 < args.questions < len(questions):
        questions = random.Random(0).sample(questions, args.questions)
    prefix = BGE_QUERY_PREFIX if "bge-" in args.embedder and "-en" in args.embedder else ""
    embedder = SentenceTransformerEmbedder(
        SentenceTransformer(args.embedder, device="cpu"), args.embedder, prefix
    )
    cross = (
        CrossEncoderReranker(CrossEncoder(args.cross_encoder, device="cpu"), args.cross_encoder)
        if args.cross_encoder
        else None
    )
    report = benchmark(corpus, questions, embedder, cross, args.rerank_k)
    report["corpus"] = args.corpus
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
