"""The EarningsIQ service: ingest transcripts, answer questions with citations."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from earningsiq.config import Settings
from earningsiq.embeddings import Embedder, build_embedder
from earningsiq.generation import (
    NOT_FOUND,
    ExtractiveGenerator,
    Generator,
    build_generator,
    resolve_citations,
)
from earningsiq.guards import (
    conflicting_figures,
    quarantine,
    uncited_sentences,
    unverified_figures,
)
from earningsiq.ingest import chunk_transcript, parse_transcript
from earningsiq.models import Answer, ScoredChunk, TranscriptMeta
from earningsiq.query import expand_shorthand, infer_period
from earningsiq.rerank import Reranker, build_reranker
from earningsiq.retrieval import Retriever
from earningsiq.store import SearchFilters, VectorStore, build_store
from earningsiq.verify import FigureVerifier, build_verifier

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestResult:
    transcript_id: str
    turns: int
    chunks: int
    speakers: list[str]


class EarningsIQ:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        generator: Generator,
        top_k: int = 6,
        chunk_max_words: int = 180,
        guarded: bool = True,
        reranker: Reranker | None = None,
        verifier: FigureVerifier | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.generator = generator
        # Hashing embeddings match words, not meaning. Fused with BM25 they lowered recall on
        # real filings (docs/BENCHMARKS.md), so they only widen the reranker's candidates.
        vector_weight = 0.0 if embedder.name.startswith("hashing") and reranker is None else 1.0
        self.retriever = Retriever(
            store, embedder, top_k=top_k, vector_weight=vector_weight, reranker=reranker
        )
        self.verifier = verifier
        self.chunk_max_words = chunk_max_words
        self.guarded = guarded

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> EarningsIQ:
        s = settings or Settings.from_env()
        embedder = build_embedder(s.embedder, s.embedding_dim)
        return cls(
            store=build_store(s.database_url, embedder.dim),
            embedder=embedder,
            generator=build_generator(s.generator, s.generator_model),
            top_k=s.top_k,
            chunk_max_words=s.chunk_max_words,
            reranker=build_reranker(s.reranker),
            verifier=build_verifier(s.verifier_path),
        )

    def ingest(self, raw_text: str, meta: TranscriptMeta) -> IngestResult:
        transcript = parse_transcript(raw_text, meta)
        chunks = chunk_transcript(transcript, max_words=self.chunk_max_words)
        if not chunks:
            raise ValueError(f"Transcript {meta.transcript_id} produced no chunks")
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.add(chunks, vectors)
        log.info(
            "ingested %s: %d turns, %d chunks",
            meta.transcript_id,
            len(transcript.turns),
            len(chunks),
        )
        return IngestResult(
            meta.transcript_id, len(transcript.turns), len(chunks), transcript.speakers
        )

    def _retrieve(
        self, question: str, filters: SearchFilters | None, top_k: int | None
    ) -> list[ScoredChunk]:
        """Search the period named in the question first, unless the caller chose one."""
        inferred = infer_period(question, filters) if self.guarded else None
        if inferred is not None:
            hits = self.retriever.retrieve(question, inferred, top_k)
            if hits:
                return hits
        return self.retriever.retrieve(question, filters, top_k)

    def ask(
        self, question: str, filters: SearchFilters | None = None, top_k: int | None = None
    ) -> Answer:
        started = time.perf_counter()
        asked = expand_shorthand(question) if self.guarded else question
        hits = self._retrieve(asked, filters, top_k)
        removed: list[str] = []
        if self.guarded:
            hits, removed = quarantine(hits)
            if removed:
                log.warning("withheld %d instruction-like sentence(s)", len(removed))
        raw = self.generator.generate(asked, hits) if hits else NOT_FOUND
        if raw.strip() == NOT_FOUND:
            return Answer(
                question,
                NOT_FOUND,
                grounded=False,
                quarantined=removed,
                model=self.generator.name,
            )
        text, citations, grounded = resolve_citations(raw, hits)
        unverified = unverified_figures(text, hits) if self.guarded else []
        uncited = uncited_sentences(text) if self.guarded else []
        conflicts = conflicting_figures(asked, hits) if self.guarded else []
        # Only the offline answerer needs this: a language model can judge a paraphrase.
        loose = (
            self.generator.unmatched_terms(asked, text, hits)
            if self.guarded and isinstance(self.generator, ExtractiveGenerator)
            else []
        )
        grounded = grounded and not (unverified or uncited or conflicts or loose)
        # A warning only: the verifier flags about 1 in 15 correct figures.
        misattributed = (
            self.verifier.misattributed_figures(text, hits)
            if self.guarded and self.verifier is not None
            else []
        )
        log.info(
            "answered in %.0f ms (%d hits, %d citations, grounded=%s)",
            (time.perf_counter() - started) * 1000,
            len(hits),
            len(citations),
            grounded,
        )
        return Answer(
            question,
            text,
            citations,
            grounded=grounded,
            unverified_figures=unverified,
            misattributed_figures=misattributed,
            uncited_sentences=uncited,
            unmatched_terms=loose,
            conflicts=conflicts,
            quarantined=removed,
            model=self.generator.name,
        )
