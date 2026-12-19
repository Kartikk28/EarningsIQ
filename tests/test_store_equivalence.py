"""The indexed store must rank exactly like the simple one, and survive threads."""

import random
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from earningsiq.embeddings import HashingEmbedder
from earningsiq.models import Chunk, Section
from earningsiq.store import InMemoryStore, SearchFilters
from tests.reference_store import ReferenceStore

WORDS = (
    "revenue margin guidance cash flow growth robot backlog orders pricing tariff debt "
    "buyback hiring cloud services quarter outlook 2025 2026 46.2% 412 segment capex"
).split()
EMBEDDER = HashingEmbedder(64)
FILTERS = [
    None,
    SearchFilters(),
    SearchFilters(ticker="bbb"),
    SearchFilters(fiscal_year=2025, fiscal_quarter=2),
    SearchFilters(section=Section.QA),
    SearchFilters(speaker="chen"),
    SearchFilters(ticker="AAA", fiscal_year=2026, section=Section.PREPARED_REMARKS, speaker="Lee"),
    SearchFilters(ticker="NONE"),
]


def make_call(rng: random.Random, number: int, size: int = 12) -> list[Chunk]:
    ticker, year, quarter = ("AAA", "BBB", "CCC")[number % 3], 2025 + number % 2, number % 4 + 1
    return [
        Chunk(
            chunk_id=f"T{number}:{i}",
            transcript_id=f"T{number}",
            ticker=ticker,
            fiscal_year=year,
            fiscal_quarter=quarter,
            speaker=rng.choice(["Laura Chen", "Sam Lee"]),
            role=None,
            section=rng.choice([Section.PREPARED_REMARKS, Section.QA]),
            turn_index=i,
            # Short texts from few words, so duplicates and tied scores are common.
            text=" ".join(rng.choices(WORDS, k=rng.randint(1, 9))),
        )
        for i in range(size)
    ]


def add(store, chunks: list[Chunk]) -> None:
    store.add(chunks, EMBEDDER.embed([c.text for c in chunks]))


def assert_same(fast: InMemoryStore, slow: ReferenceStore, rng: random.Random) -> None:
    assert len(fast) == len(slow)
    for filters in FILTERS:
        query = " ".join(rng.choices([*WORDS, "unseen"], k=rng.randint(1, 5)))
        for k in (1, 7, 1000):
            a, b = (s.keyword_search(query, k, filters) for s in (fast, slow))
            # Exact equality: same chunks, same order, same floats.
            assert [(h.chunk.chunk_id, h.score) for h in a] == [
                (h.chunk.chunk_id, h.score) for h in b
            ]
            vector = EMBEDDER.embed([query])[0]
            a, b = (s.vector_search(vector, k, filters) for s in (fast, slow))
            # BLAS may round the same product differently by batch size, so compare scores
            # rank by rank and check each chunk really has the score it was given.
            assert len(a) == len(b)
            assert np.allclose([h.score for h in a], [h.score for h in b], atol=1e-6)
            texts = EMBEDDER.embed([h.chunk.text for h in a]) if a else np.zeros((0, 64))
            assert np.allclose(texts @ vector, [h.score for h in a], atol=1e-6)
            assert len({h.chunk.chunk_id for h in a}) == len(a)


@pytest.mark.parametrize("synonyms", ["off", "always"])
def test_matches_reference_through_adds_replacements_and_deletes(synonyms):
    rng = random.Random(5)
    fast, slow = InMemoryStore(synonyms=synonyms), ReferenceStore(synonyms=synonyms == "always")
    for step in range(120):
        number = rng.randrange(60)
        if rng.random() < 0.3:
            assert fast.delete_transcript(f"T{number}") == slow.delete_transcript(f"T{number}")
        else:
            chunks = make_call(rng, number, rng.randint(1, 25))
            add(fast, chunks)
            add(slow, chunks)
        if step % 10 == 9:
            assert_same(fast, slow, rng)


def test_tied_scores_have_a_fixed_order():
    base = make_call(random.Random(0), 0, 1)[0]
    chunks = [replace(base, chunk_id=f"c{i}", text="gross margin rose") for i in range(50)]
    store = InMemoryStore()
    add(store, chunks)
    newest_first = [h.chunk.chunk_id for h in store.keyword_search("margin", 3)]
    oldest_first = [
        h.chunk.chunk_id for h in store.vector_search(EMBEDDER.embed(["gross margin rose"])[0], 3)
    ]
    assert newest_first == ["c49", "c48", "c47"]
    assert oldest_first == ["c0", "c1", "c2"]


def test_deleted_rows_are_reclaimed():
    rng = random.Random(1)
    fast, slow = InMemoryStore(synonyms="off"), ReferenceStore()
    for number in range(80):
        chunks = make_call(rng, number)
        chunks[0] = replace(chunks[0], text=f"codename{number}")
        add(fast, chunks)
        add(slow, chunks)
    for number in range(60):
        fast.delete_transcript(f"T{number}")
        slow.delete_transcript(f"T{number}")
    live = len(fast)
    assert live == 20 * 12
    assert len(fast._chunks) < live + 256  # at most one batch of deleted rows is waiting
    assert "codename0" not in fast._term_ids  # words used only by deleted rows are gone
    assert_same(fast, slow, rng)


def test_synonyms_are_a_fallback():
    base = make_call(random.Random(0), 0, 1)[0]
    store = InMemoryStore()
    add(
        store,
        [
            replace(base, chunk_id="a", text="We completed the share repurchase."),
            replace(base, chunk_id="b", text="Sales rose in Europe."),
            replace(base, chunk_id="c", text="Revenue rose in Asia."),
        ],
    )
    assert [h.chunk.chunk_id for h in store.keyword_search("buyback", 5)] == ["a"]
    assert [h.chunk.chunk_id for h in store.keyword_search("revenue", 5)] == ["c"]


def test_rejected_add_keeps_the_old_version():
    store = InMemoryStore()
    rng = random.Random(2)
    add(store, make_call(rng, 0))
    old = make_call(rng, 1)
    add(store, old)
    with pytest.raises(ValueError, match="dimensions"):
        store.add(old, np.zeros((len(old), 8), dtype=np.float32))
    with pytest.raises(ValueError, match="same length"):
        store.add(old, np.zeros((1, 64), dtype=np.float32))
    assert len(store) == 24


def test_concurrent_adds_deletes_and_searches():
    """Regression: the old store raised IndexError and lost chunks under threads."""
    rng = random.Random(3)
    calls = [make_call(rng, n, 20) for n in range(40)]
    vectors = [EMBEDDER.embed([c.text for c in call]) for call in calls]
    store = InMemoryStore()
    query = EMBEDDER.embed(["revenue growth"])[0]

    def write(n: int) -> None:
        for _ in range(6):
            store.add(calls[n], vectors[n])
            if n % 2:
                store.delete_transcript(f"T{n}")
        if n % 2 == 0:
            store.add(calls[n], vectors[n])

    def read(_: int) -> None:
        for _ in range(60):
            filters = SearchFilters(ticker="AAA")
            for hits in (
                store.keyword_search("revenue growth", 10),
                store.vector_search(query, 10),
                store.keyword_search("margin", 10, filters),
            ):
                assert all(h.chunk is not None for h in hits)
            # A replaced transcript is seen whole or not at all.
            assert all(t.chunk_count == 20 for t in store.list_transcripts())

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads as often as possible
    try:
        with ThreadPoolExecutor(12) as pool:
            futures = [pool.submit(write, n) for n in range(40)]
            futures += [pool.submit(read, n) for n in range(8)]
            for f in futures:
                f.result()
    finally:
        sys.setswitchinterval(interval)

    assert {t.transcript_id for t in store.list_transcripts()} == {f"T{n}" for n in range(0, 40, 2)}
    assert len(store) == 20 * 20
    slow = ReferenceStore()
    order = sorted(range(0, 40, 2), key=lambda n: store._rows[f"T{n}"][0])
    for n in order:
        slow.add(calls[n], vectors[n])
    a, b = (s.keyword_search("revenue growth", 1000) for s in (store, slow))
    assert [(h.chunk.chunk_id, h.score) for h in a] == [(h.chunk.chunk_id, h.score) for h in b]
