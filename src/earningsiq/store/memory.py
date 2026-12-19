"""In-process store: exact cosine search plus Okapi BM25 over an inverted index.

Re-ingesting a transcript replaces its previous chunks, so ingestion is idempotent.

Ranking is deterministic. Equal keyword scores put the most recently added chunk first;
equal vector scores put the earliest added chunk first.

One lock guards every read and write, so the store can be shared between threads. A search
sees a transcript either before or after it is replaced, never half way.
"""

from __future__ import annotations

import math
import threading
from array import array
from collections import Counter
from typing import Literal

import numpy as np

from earningsiq.embeddings import tokenize
from earningsiq.lexicon import expand_terms
from earningsiq.models import Chunk, ScoredChunk
from earningsiq.store.base import SearchFilters, TranscriptSummary

Synonyms = Literal["off", "fallback", "always"]

# Deleted rows stay in the arrays until there are enough of them to be worth a rebuild.
_MIN_DEAD = 256
_MAX_DEAD_SHARE = 0.25
# Vectorised and document-order sums can differ in the last bits. Rows this close to the
# cut-off are scored again exactly.
_ROUNDING = 1e-9

_TICKER, _YEAR, _QUARTER, _SECTION, _SPEAKER = range(5)


class InMemoryStore:
    """``synonyms`` controls finance synonyms in keyword search.

    ``fallback`` searches the question's own words and tries synonyms only if those
    words match nothing. ``off`` never adds synonyms. ``always`` is the original behaviour.
    The last two are kept for benchmarks.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, synonyms: Synonyms = "fallback"):
        self.k1, self.b = k1, b
        self.synonyms = synonyms
        self._lock = threading.RLock()
        self._reset()

    def _reset(self) -> None:
        self._chunks: list[Chunk | None] = []  # None marks a deleted row
        self._doc_terms: list[np.ndarray] = []  # term ids in document order
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._alive = np.zeros(0, dtype=bool)
        self._lengths = np.zeros(0, dtype=np.int64)
        self._meta = np.zeros((0, 5), dtype=np.int64)
        self._live = 0
        self._rows: dict[str, list[int]] = {}
        self._term_ids: dict[str, int] = {}
        self._postings: list[tuple[array[int], array[int]]] = []  # (rows, frequencies)
        self._codes: dict[str, int] = {}  # tickers, sections and speakers as integers

    def __len__(self) -> int:
        with self._lock:
            return self._live

    # -- writes ---------------------------------------------------------------------------

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        vectors = np.asarray(vectors, dtype=np.float32)
        tokens = [tokenize(c.text) for c in chunks]  # slow part, so outside the lock
        replaced = {c.transcript_id for c in chunks}
        with self._lock:
            # Check before deleting, so a rejected call leaves the old version in place.
            kept = self._live - sum(len(self._rows.get(t, ())) for t in replaced)
            if kept and vectors.shape[1] != self._vectors.shape[1]:
                raise ValueError(
                    f"vectors have {vectors.shape[1]} dimensions, "
                    f"the store has {self._vectors.shape[1]}"
                )
            for transcript_id in replaced:
                self.delete_transcript(transcript_id)
            start, end = len(self._chunks), len(self._chunks) + len(chunks)
            self._reserve(end, vectors.shape[1])
            self._vectors[start:end] = vectors
            self._alive[start:end] = True
            for row, (chunk, words) in enumerate(zip(chunks, tokens, strict=True), start):
                self._index_row(row, chunk, words)
            self._chunks.extend(chunks)
            self._live += len(chunks)

    def _index_row(self, row: int, chunk: Chunk, words: list[str]) -> None:
        ids = []
        for word in words:
            term = self._term_ids.setdefault(word, len(self._postings))
            if term == len(self._postings):
                self._postings.append((array("i"), array("i")))
            ids.append(term)
        for term, freq in Counter(ids).items():
            rows, freqs = self._postings[term]
            rows.append(row)
            freqs.append(freq)
        self._doc_terms.append(np.asarray(ids, dtype=np.int32))
        self._lengths[row] = len(ids)
        self._meta[row] = (
            self._code(chunk.ticker),
            chunk.fiscal_year,
            chunk.fiscal_quarter,
            self._code(chunk.section.value),
            self._code(chunk.speaker),
        )
        self._rows.setdefault(chunk.transcript_id, []).append(row)

    def _code(self, value: str) -> int:
        return self._codes.setdefault(value, len(self._codes))

    def _reserve(self, rows: int, dim: int) -> None:
        """Grow by doubling, so adding many transcripts copies each row only a few times."""
        capacity = len(self._alive)
        if rows <= capacity:
            return
        capacity = max(rows, 2 * capacity, 64)

        def grow(old: np.ndarray, *shape: int) -> np.ndarray:
            new = np.zeros((capacity, *shape), dtype=old.dtype)
            if len(old):
                new[: len(old)] = old
            return new

        self._vectors = grow(self._vectors, dim)
        self._alive = grow(self._alive)
        self._lengths = grow(self._lengths)
        self._meta = grow(self._meta, 5)

    def delete_transcript(self, transcript_id: str) -> int:
        with self._lock:
            rows = self._rows.pop(transcript_id, [])
            if not rows:
                return 0
            self._live -= len(rows)
            if not self._live:
                self._reset()
                return len(rows)
            self._alive[rows] = False
            for row in rows:
                self._chunks[row] = None
            dead = len(self._chunks) - self._live
            if dead >= _MIN_DEAD and dead > _MAX_DEAD_SHARE * len(self._chunks):
                self._compact()
            return len(rows)

    def _compact(self) -> None:
        """Drop deleted rows and renumber the rest, keeping their order."""
        n = len(self._chunks)
        keep = np.flatnonzero(self._alive[:n])
        new_row = np.full(n, -1, dtype=np.int64)
        new_row[keep] = np.arange(len(keep))
        self._chunks = [self._chunks[i] for i in keep]
        self._doc_terms = [self._doc_terms[i] for i in keep]
        self._vectors = self._vectors[keep]
        self._lengths = self._lengths[keep]
        self._meta = self._meta[keep]
        self._alive = np.ones(len(keep), dtype=bool)
        self._rows = {t: [int(new_row[r]) for r in rows] for t, rows in self._rows.items()}
        # Terms used only by deleted rows go too, or the vocabulary would grow for ever.
        term_ids: dict[str, int] = {}
        postings: list[tuple[array[int], array[int]]] = []
        new_term = np.zeros(len(self._postings), dtype=np.int32)
        for word, term in self._term_ids.items():
            rows = new_row[np.asarray(self._postings[term][0], dtype=np.int64)]
            ok = rows >= 0
            if not ok.any():
                continue
            freqs = np.asarray(self._postings[term][1])[ok]
            new_term[term] = term_ids[word] = len(postings)
            postings.append((array("i", rows[ok].tolist()), array("i", freqs.tolist())))
        self._term_ids, self._postings = term_ids, postings
        self._doc_terms = [new_term[ids] for ids in self._doc_terms]

    # -- reads ----------------------------------------------------------------------------

    def _eligible(self, filters: SearchFilters | None) -> np.ndarray | None:
        """Boolean mask of rows that may be returned, or None when every row may be."""
        n = len(self._chunks)
        if filters is None or filters == SearchFilters():
            return None if self._live == n else self._alive[:n]
        mask = self._alive[:n].copy()
        meta = self._meta[:n]
        if filters.ticker:
            mask &= meta[:, _TICKER] == self._codes.get(filters.ticker.upper(), -1)
        if filters.fiscal_year is not None:
            mask &= meta[:, _YEAR] == filters.fiscal_year
        if filters.fiscal_quarter is not None:
            mask &= meta[:, _QUARTER] == filters.fiscal_quarter
        if filters.section is not None:
            mask &= meta[:, _SECTION] == self._codes.get(filters.section.value, -1)
        if filters.speaker:
            wanted = filters.speaker.lower()
            matching = np.array([wanted in name.lower() for name in self._codes], dtype=bool)
            mask &= matching[meta[:, _SPEAKER]]
        return mask

    def _hit(self, row: int) -> Chunk:
        chunk = self._chunks[row]
        assert chunk is not None  # masks never select deleted rows
        return chunk

    def vector_search(
        self, query_vector: np.ndarray, k: int, filters: SearchFilters | None = None
    ) -> list[ScoredChunk]:
        query = np.asarray(query_vector, dtype=np.float32)
        with self._lock:
            n = len(self._chunks)
            mask = self._eligible(filters)
            rows = np.arange(n) if mask is None else np.flatnonzero(mask)
            if not len(rows) or k <= 0:
                return []
            if 4 * len(rows) > n:  # cheaper to score everything than to copy most rows
                sims = (self._vectors[:n] @ query)[rows]
            else:
                sims = self._vectors[rows] @ query
            best = np.arange(len(rows))
            if k < len(rows):
                best = np.flatnonzero(sims >= np.partition(sims, -k)[-k])
            best = best[np.argsort(-sims[best], kind="stable")][:k]
            return [
                ScoredChunk(self._hit(rows[i]), float(sims[i]), vector_score=float(sims[i]))
                for i in best
            ]

    def keyword_search(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> list[ScoredChunk]:
        terms = set(tokenize(query))
        if not terms or k <= 0:
            return []
        with self._lock:
            mask = self._eligible(filters)
            if self.synonyms == "always":
                return self._bm25(expand_terms(terms), k, mask)
            hits = self._bm25(terms, k, mask)
            if not hits and self.synonyms == "fallback":
                hits = self._bm25(expand_terms(terms), k, mask)
            return hits

    def _bm25(self, terms: set[str], k: int, mask: np.ndarray | None) -> list[ScoredChunk]:
        """Score with statistics of the eligible rows only, as if nothing else were stored."""
        total = len(self._chunks)
        n = total if mask is None else int(mask.sum())
        if not n:
            return []
        lengths = self._lengths[:total]
        avg_len = int(lengths.sum() if mask is None else lengths[mask].sum()) / n or 1.0
        k1, b = self.k1, self.b
        scores = np.zeros(total)
        matched = np.zeros(total, dtype=bool)
        idf: dict[int, float] = {}
        for word in terms:
            term = self._term_ids.get(word)
            if term is None:
                continue
            rows, freqs = (np.array(p, dtype=np.int64) for p in self._postings[term])
            if mask is not None:
                eligible = mask[rows]
                rows, freqs = rows[eligible], freqs[eligible]
            df = len(rows)
            if not df:
                continue
            idf[term] = math.log(1 + (n - df + 0.5) / (df + 0.5))
            saturation = freqs + k1 * (1 - b + b * lengths[rows] / avg_len)
            scores[rows] += idf[term] * freqs * (k1 + 1) / saturation
            matched[rows] = True

        found = np.flatnonzero(matched)
        if k < len(found):
            values = scores[found]
            found = found[values >= np.partition(values, -k)[-k] - _ROUNDING]
        exact: list[tuple[float, int]] = []
        for row in found.tolist():
            length = int(lengths[row])
            score = 0.0
            for term, freq in Counter(t for t in self._doc_terms[row].tolist() if t in idf).items():
                denom = freq + k1 * (1 - b + b * length / avg_len)
                score += idf[term] * freq * (k1 + 1) / denom
            exact.append((score, row))
        exact.sort(reverse=True)
        return [ScoredChunk(self._hit(row), s, keyword_score=s) for s, row in exact[:k]]

    def list_transcripts(self) -> list[TranscriptSummary]:
        with self._lock:
            summaries = []
            for transcript_id, rows in sorted(self._rows.items()):
                c = self._hit(rows[0])
                summaries.append(
                    TranscriptSummary(
                        transcript_id, c.ticker, c.fiscal_year, c.fiscal_quarter, len(rows)
                    )
                )
            return summaries
