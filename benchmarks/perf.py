"""Ingest speed and query latency of the in-memory store, old against new.

    python -m benchmarks.perf --chunks 10000 --queries 200 --rounds 3

Load is synthetic: 150-word passages shuffled together from FinQA sentences, 50 per
transcript. Query texts are FinQA test questions. One thread. Each round measures every
query again, and the report shows the spread over rounds.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

# Must be set before numpy loads its BLAS.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np  # noqa: E402

from benchmarks.finqa import Corpus  # noqa: E402
from earningsiq.embeddings import HashingEmbedder  # noqa: E402
from earningsiq.models import Chunk, Section  # noqa: E402
from earningsiq.store import InMemoryStore, SearchFilters  # noqa: E402
from tests.reference_store import ReferenceStore  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
PER_CALL, WORDS, K = 50, 150, 30
CASES = {"all": None, "one transcript": SearchFilters(ticker="C3", fiscal_year=2000)}


def synthetic(n: int, sentences: list[str], rng: random.Random) -> list[Chunk]:
    chunks = []
    for i in range(n):
        words: list[str] = []
        while len(words) < WORDS:
            words += rng.choice(sentences).split()
        call = i // PER_CALL
        chunks.append(
            Chunk(
                chunk_id=f"T{call}:{i}",
                transcript_id=f"T{call}",
                ticker=f"C{call % 250}",
                fiscal_year=2000 + call // 250,
                fiscal_quarter=1,
                speaker="Synthetic",
                role=None,
                section=Section.UNKNOWN,
                turn_index=i % PER_CALL,
                text=" ".join(words[:WORDS]),
            )
        )
    return chunks


def latency(store: Any, queries: list[str], vectors: np.ndarray, filters: Any) -> dict[str, float]:
    keyword, vector = [], []
    for text, v in zip(queries, vectors, strict=True):
        t0 = time.perf_counter()
        store.keyword_search(text, K, filters)
        t1 = time.perf_counter()
        store.vector_search(v, K, filters)
        keyword.append(t1 - t0)
        vector.append(time.perf_counter() - t1)
    both = np.add(keyword, vector)
    return {
        f"{name}_{p}": float(np.quantile(ms, q) * 1000)
        for name, ms in (("keyword", keyword), ("vector", vector), ("both", both))
        for p, q in (("p50", 0.5), ("p95", 0.95))
    }


def spread(rounds: list[dict[str, float]]) -> dict[str, list[float]]:
    """[median, lowest, highest] over rounds."""
    return {
        key: [round(float(f([r[key] for r in rounds])), 2) for f in (np.median, min, max)]
        for key in rounds[0]
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--chunks", type=int, default=10_000)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    rng = random.Random(7)
    corpus = Corpus(["test"])
    sentences = [s for r in corpus.records["test"] for s in r["pre_text"] + r["post_text"]]
    sentences = [s for s in sentences if len(s.split()) > 3]
    queries = rng.sample([q.text for q in corpus.questions("test")], args.queries)
    chunks = synthetic(args.chunks, sentences, rng)
    embedder = HashingEmbedder(512)
    started = time.perf_counter()
    vectors = embedder.embed([c.text for c in chunks])
    report: dict[str, Any] = {
        "data": "synthetic passages shuffled from FinQA annual-report sentences",
        "chunks": args.chunks,
        "queries": args.queries,
        "rounds": args.rounds,
        "values": "[median, lowest, highest] over rounds",
        "machine": f"{os.cpu_count()} CPUs, 1 thread used, Python {platform.python_version()}",
        "embed_s": round(time.perf_counter() - started, 1),
    }
    query_vectors = embedder.embed(queries)
    stores: dict[str, Any] = {
        "before": lambda: ReferenceStore(synonyms=True),
        "before, no synonyms": lambda: ReferenceStore(),
        "after": lambda: InMemoryStore(),
    }
    built = {}
    for name, make in stores.items():
        seconds = []
        for _ in range(args.rounds if args.chunks <= 20_000 else 1):
            store = make()
            started = time.perf_counter()
            for i in range(0, args.chunks, PER_CALL):
                store.add(chunks[i : i + PER_CALL], vectors[i : i + PER_CALL])
            seconds.append(time.perf_counter() - started)
        built[name] = store
        report[name] = {"add_s": [round(float(f(seconds)), 2) for f in (np.median, min, max)]}
        for case, filters in CASES.items():
            latency(store, queries[:2], query_vectors[:2], filters)  # warm up
            rounds = [latency(store, queries, query_vectors, filters) for _ in range(args.rounds)]
            report[name][case] = spread(rounds)
        print(name, json.dumps(report[name]), flush=True)

    slow, fast = built["before, no synonyms"], built["after"]
    plain = InMemoryStore(synonyms="off")  # without the fallback, so both do the same work
    plain.add(chunks, vectors)
    same = vector_gap = 0.0
    for text, v in zip(queries, query_vectors, strict=True):
        a, b = (s.keyword_search(text, K) for s in (slow, plain))
        same += [(h.chunk.chunk_id, h.score) for h in a] == [(h.chunk.chunk_id, h.score) for h in b]
        a, b = (s.vector_search(v, K) for s in (slow, fast))
        vector_gap = max([vector_gap, *(abs(x.score - y.score) for x, y in zip(a, b, strict=True))])
    report["same_ranking"] = {
        "keyword_queries_identical": int(same),
        "largest_vector_score_gap_at_same_rank": vector_gap,
    }
    print(json.dumps(report["same_ranking"]))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"perf-{args.chunks}.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
