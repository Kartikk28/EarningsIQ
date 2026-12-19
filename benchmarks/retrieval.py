"""Retrieval quality on FinQA, and training of the reranker.

    python -m benchmarks.retrieval train     # fits models/reranker.txt on the train split
    python -m benchmarks.retrieval eval      # writes docs/benchmarks/retrieval.json

FinQA is annual-report pages, not earnings calls.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.finqa import Corpus, Question, interval, score
from earningsiq.embeddings import HashingEmbedder
from earningsiq.models import ScoredChunk
from earningsiq.rerank import (
    DEFAULT_MODEL,
    FEATURES,
    PASSAGE_FEATURES,
    LightGBMReranker,
    build_features,
)
from earningsiq.retrieval import Retriever
from earningsiq.store import InMemoryStore
from earningsiq.store.memory import Synonyms

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "benchmarks"
ABLATION = ROOT / ".bench_cache" / "reranker-no-passage-features.txt"
SCOPES = ("open", "filtered")
PARAMS: dict[str, Any] = {
    "objective": "lambdarank",
    "num_leaves": 15,
    "learning_rate": 0.05,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
    "verbose": -1,
}
ROUNDS = 150


class PoolCapture:
    """Stands in for the reranker to collect exactly the candidates it would see."""

    name = "capture"

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        return hits


def build_store(corpus: Corpus, synonyms: Synonyms = "fallback") -> InMemoryStore:
    store = InMemoryStore(synonyms=synonyms)
    store.add(corpus.chunks, HashingEmbedder(512).embed([c.text for c in corpus.chunks]))
    return store


def train() -> None:
    import lightgbm as lgb

    corpus = Corpus()
    pool = Retriever(build_store(corpus), HashingEmbedder(512), reranker=PoolCapture())
    started = time.perf_counter()
    rows, labels, groups = [], [], []
    for scope in SCOPES:
        for q in corpus.questions("train"):
            hits = pool.candidates(q.text, q.filters if scope == "filtered" else None)
            useful = frozenset().union(*q.gold)
            y = np.array([h.chunk.chunk_id in useful for h in hits], dtype=int)
            if y.any():  # a list without a positive teaches a ranker nothing
                rows.append(build_features(q.text, hits))
                labels.append(y)
                groups.append(len(y))
    x, y = np.vstack(rows), np.concatenate(labels)
    print(f"{len(groups)} lists, {len(x)} rows, {time.perf_counter() - started:.0f}s", flush=True)
    for path, names in (
        (DEFAULT_MODEL, list(FEATURES)),
        (ABLATION, [f for f in FEATURES if f not in PASSAGE_FEATURES]),
    ):
        started = time.perf_counter()
        columns = [FEATURES.index(n) for n in names]
        data = lgb.Dataset(x[:, columns], y, group=groups, feature_name=names)
        booster = lgb.train(PARAMS, data, ROUNDS)
        path.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(path))
        gain = booster.feature_importance("gain")
        share = {names[i]: round(float(gain[i] / gain.sum()), 3) for i in np.argsort(-gain)}
        print(f"{path.name}: {time.perf_counter() - started:.0f}s, gain {share}", flush=True)


def run(retriever: Retriever, questions: list[Question], scope: str) -> dict[str, np.ndarray]:
    rows = []
    for q in questions:
        hits = retriever.retrieve(q.text, q.filters if scope == "filtered" else None, top_k=20)
        rows.append(score([h.chunk.chunk_id for h in hits], q.gold))
    return {m: np.array([r[m] for r in rows]) for m in rows[0]}


Scores = dict[str, dict[str, np.ndarray]]


def summarise(
    scores: Scores, questions: list[Question], pairs: dict[str, tuple[str, str]]
) -> dict[str, Any]:
    """Means, paired differences with intervals, and results by type of gold evidence."""
    kinds = np.array([q.evidence for q in questions])
    return {
        "systems": {n: {m: interval(v) for m, v in s.items()} for n, s in scores.items()},
        "differences": {
            label: {m: interval(scores[a][m] - scores[b][m]) for m in ("R@6", "MRR")}
            for label, (a, b) in pairs.items()
        },
        "by_evidence": {
            kind: {
                "questions": int((kinds == kind).sum()),
                **{
                    n: {m: round(float(s[m][kinds == kind].mean()), 4) for m in ("R@1", "R@6")}
                    for n, s in scores.items()
                },
            }
            for kind in sorted(set(kinds))
        },
    }


def latency(retriever: Retriever, questions: list[Question], rounds: int = 3) -> dict[str, Any]:
    """Milliseconds per open-corpus question, [median, lowest, highest] over rounds."""
    p50, p95 = [], []
    for _ in range(rounds):
        ms = []
        for q in questions:
            started = time.perf_counter()
            retriever.retrieve(q.text)
            ms.append(1000 * (time.perf_counter() - started))
        p50.append(np.quantile(ms, 0.5))
        p95.append(np.quantile(ms, 0.95))
    return {
        name: [round(float(f(v)), 1) for f in (np.median, min, max)]
        for name, v in (("p50_ms", p50), ("p95_ms", p95))
    }


def evaluate() -> None:
    corpus = Corpus()
    embedder = HashingEmbedder(512)
    store = build_store(corpus)
    always = InMemoryStore(synonyms="always")
    always.add(corpus.chunks, embedder.embed([c.text for c in corpus.chunks]))
    systems: dict[str, Callable[[], Retriever]] = {
        "bm25, synonyms always (before)": lambda: Retriever(always, embedder, vector_weight=0),
        "hybrid, synonyms always (before)": lambda: Retriever(always, embedder),
        "dense hashing": lambda: Retriever(store, embedder, keyword_weight=0),
        "bm25": lambda: Retriever(store, embedder, vector_weight=0),
        "hybrid (default)": lambda: Retriever(store, embedder),
        "reranked": lambda: Retriever(store, embedder, reranker=LightGBMReranker()),
        "reranked, no passage features": lambda: Retriever(
            store, embedder, reranker=LightGBMReranker(ABLATION)
        ),
    }
    pairs = {
        "hybrid - bm25 (before)": (
            "hybrid, synonyms always (before)",
            "bm25, synonyms always (before)",
        ),
        "hybrid - bm25": ("hybrid (default)", "bm25"),
        "bm25: synonyms as fallback - always": ("bm25", "bm25, synonyms always (before)"),
        "default now - before": ("hybrid (default)", "hybrid, synonyms always (before)"),
        "reranked - bm25": ("reranked", "bm25"),
        "reranked - hybrid": ("reranked", "hybrid (default)"),
        "reranked without passage features - bm25": ("reranked, no passage features", "bm25"),
    }
    report: dict[str, Any] = {
        "data": "FinQA: annual-report pages, not earnings calls",
        "chunks": len(corpus.chunks),
        "intervals": "[mean, low, high], 95% bootstrap over questions",
    }
    for split in ("dev", "test"):
        questions = corpus.questions(split)
        report[split] = {"questions": len(questions)}
        for scope in SCOPES:
            scores = {n: run(make(), questions, scope) for n, make in systems.items()}
            report[split][scope] = summarise(scores, questions, pairs)
            print(f"\n{split}, {scope}, {len(questions)} questions")
            for n, s in scores.items():
                print(f"  {n:34s}", " ".join(f"{m}={v.mean():.3f}" for m, v in s.items()))
            for label, d in report[split][scope]["differences"].items():
                print(f"  {label:42s}", d, flush=True)
    timed = corpus.questions("test")[:300]
    report["latency_open_300_questions"] = {
        n: latency(systems[n](), timed) for n in ("bm25", "hybrid (default)", "reranked")
    }
    print(report["latency_open_300_questions"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "retrieval.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("command", choices=["train", "eval"])
    train() if parser.parse_args().command == "train" else evaluate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
