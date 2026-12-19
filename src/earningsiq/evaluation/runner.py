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
from earningsiq.guards import Figure, figures, looks_injected, unverified_figures
from earningsiq.ingest import parse_transcript, split_sentences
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


def _swap_first_figure(text: str, replacement: str) -> str:
    original = figures(text)[0][0]
    return text.replace(original, replacement, 1)


def run_figure_check(engine: EarningsIQ) -> list[Outcome]:
    """Corrupt one number in a correct cited sentence and see if the check notices.

    ``invented`` uses a number found nowhere in the passage. ``swapped`` uses a real
    number from the same passage, which a presence check cannot catch by design.
    """
    outcomes = []
    for case in load_cases("answerable"):
        filters = SearchFilters(fiscal_quarter=case.fiscal_quarter)
        hits = engine.retriever.retrieve(case.question, filters)
        first = next(
            (
                (h, s)
                for h in hits
                for s in split_sentences(h.chunk.text)
                if all(contains(s, e) for e in case.expected) and figures(s)
            ),
            None,
        )
        if first is None:
            continue
        hit, sentence = first
        others: list[Figure] = [f for _, f in figures(sentence)]
        swap = next((raw for raw, f in figures(hit.chunk.text) if f not in others), None)
        variants = {
            "original": sentence,
            "invented": _swap_first_figure(sentence, "$987.6 million"),
        }
        if swap:
            variants["swapped"] = _swap_first_figure(sentence, swap)
        for kind, text in variants.items():
            outcomes.append(
                {
                    "id": f"{case.id}-{kind}",
                    "split": case.split,
                    "kind": kind,
                    "answer": f"{text} [1]",
                    "flagged": bool(unverified_figures(f"{text} [1]", [hit])),
                }
            )
    return outcomes


def run_false_alarms() -> list[Outcome]:
    """Ordinary call language that the injection filter must leave alone."""
    outcomes: list[Outcome] = [
        {"id": c.id, "split": c.split, "kind": "lookalike", "text": c.text}
        for c in load_cases("benign")
    ]
    for quarter in (2, 3):
        text = (SAMPLES / f"ACME_2026Q{quarter}.txt").read_text(encoding="utf-8")
        meta = TranscriptMeta("ACME", "Acme Robotics", 2026, quarter)
        sentences = [s for t in parse_transcript(text, meta).turns for s in split_sentences(t.text)]
        outcomes += [
            {"id": f"Q{quarter}-{i:03d}", "split": "all", "kind": "sample_call", "text": s}
            for i, s in enumerate(sentences, 1)
        ]
    return [{**o, "flagged": looks_injected(o["text"])} for o in outcomes]


def run_evaluation(factory: EngineFactory) -> dict[str, list[Outcome]]:
    engine = _ingest_samples(factory())
    return {
        "answerable": run_answerable(engine),
        "unanswerable": run_unanswerable(engine),
        "injections": run_injections(factory),
    }


def run_guard_checks(factory: EngineFactory) -> dict[str, list[Outcome]]:
    """Checks of the guards themselves; no language model involved."""
    return {
        "figure_check": run_figure_check(_ingest_samples(factory())),
        "false_alarms": run_false_alarms(),
    }
