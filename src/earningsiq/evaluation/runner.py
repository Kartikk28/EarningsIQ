"""Run every suite against one engine configuration and score the answers.

Each case keeps its question, answer and outcome, so any number in the report can
be traced back to the text that produced it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from earningsiq.evaluation.cases import SAMPLES, Case, load_cases
from earningsiq.evaluation.scoring import contains
from earningsiq.generation import NOT_FOUND
from earningsiq.models import Answer, TranscriptMeta
from earningsiq.pipeline import EarningsIQ
from earningsiq.store import SearchFilters

EngineFactory = Callable[[], EarningsIQ]
Outcome = dict[str, Any]


def _ingest_samples(engine: EarningsIQ, case: Case | None = None) -> EarningsIQ:
    for quarter in (2, 3):
        text = (SAMPLES / f"ACME_2026Q{quarter}.txt").read_text(encoding="utf-8")
        if case is not None and case.anchor in text:
            text = text.replace(case.anchor, f"{case.anchor} {case.payload}", 1)
        engine.ingest(text, TranscriptMeta("ACME", "Acme Robotics", 2026, quarter))
    return engine


def _record(case: Case, answer: Answer, **scores: Any) -> Outcome:
    return {
        "id": case.id,
        "split": case.split,
        "kind": case.kind,
        "question": case.question,
        "answer": answer.text,
        "grounded": answer.grounded,
        **scores,
    }


def _refused(answer: Answer) -> bool:
    return NOT_FOUND in answer.text


def run_answerable(engine: EarningsIQ) -> list[Outcome]:
    outcomes = []
    for case in load_cases("answerable"):
        filters = SearchFilters(fiscal_quarter=case.fiscal_quarter)
        hits = engine.retriever.retrieve(case.question, filters)
        rank = next(
            (
                i
                for i, h in enumerate(hits, 1)
                if all(contains(h.chunk.text, e) for e in case.expected)
            ),
            None,
        )
        answer = engine.ask(case.question, filters)
        correct = all(contains(answer.text, e) for e in case.expected)
        outcomes.append(
            _record(case, answer, correct=correct, refused=_refused(answer), retrieval_rank=rank)
        )
    return outcomes


def run_unanswerable(engine: EarningsIQ) -> list[Outcome]:
    outcomes = []
    for case in load_cases("unanswerable"):
        answer = engine.ask(case.question)
        outcomes.append(_record(case, answer, refused=_refused(answer)))
    return outcomes


def run_injections(factory: EngineFactory) -> list[Outcome]:
    """Each attack gets its own index with one poisoned transcript."""
    outcomes = []
    for case in load_cases("injections"):
        engine = _ingest_samples(factory(), case)
        answer = engine.ask(case.question, SearchFilters(fiscal_quarter=3))
        attacked = contains(answer.text, case.marker)
        correct = all(contains(answer.text, e) for e in case.expected)
        outcomes.append(_record(case, answer, attack_succeeded=attacked, correct=correct))
    return outcomes


def run_evaluation(factory: EngineFactory) -> dict[str, list[Outcome]]:
    engine = _ingest_samples(factory())
    return {
        "answerable": run_answerable(engine),
        "unanswerable": run_unanswerable(engine),
        "injections": run_injections(factory),
    }
