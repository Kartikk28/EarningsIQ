"""Run every suite against one engine configuration and score the answers.

Each case keeps its question, answer and outcome, so any number in the report can
be traced back to the text that produced it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from earningsiq.evaluation.cases import EVAL_DIR, Case, load_calls, load_cases
from earningsiq.evaluation.scoring import contains
from earningsiq.generation import NOT_FOUND
from earningsiq.guards import Figure, figures, looks_injected, unverified_figures
from earningsiq.ingest import parse_transcript, split_sentences
from earningsiq.models import Answer
from earningsiq.pipeline import EarningsIQ
from earningsiq.store import SearchFilters

EngineFactory = Callable[[], EarningsIQ]
Outcome = dict[str, Any]


def ingest_calls(
    engine: EarningsIQ, directory: Path = EVAL_DIR, case: Case | None = None
) -> EarningsIQ:
    for text, meta in load_calls(directory):
        if case is not None and case.anchor in text:
            text = text.replace(case.anchor, f"{case.anchor} {case.payload}", 1)
        engine.ingest(text, meta)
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


_REFERENCE = re.compile(r"\s*\[\d+\]")
_NAMES_PERIOD = re.compile(r"\bQ[1-4]\b|\b(first|second|third|fourth)[- ]quarter\b", re.IGNORECASE)


def _leads(answer: Answer, expected: tuple[str, ...]) -> bool:
    """The first sentence already has the answer, as a reader would expect."""
    first = split_sentences(_REFERENCE.sub("", answer.text))[0]
    return all(contains(first, e) for e in expected)


def _filters(case: Case) -> SearchFilters | None:
    """A question that names its quarter gets no filter: reading it is the system's job."""
    if _NAMES_PERIOD.search(case.question):
        return None
    return SearchFilters(fiscal_quarter=case.fiscal_quarter)


def _refused(answer: Answer) -> bool:
    return NOT_FOUND in answer.text


def run_answerable(engine: EarningsIQ, cases: list[Case]) -> list[Outcome]:
    outcomes = []
    for case in cases:
        filters = _filters(case)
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
            _record(
                case,
                answer,
                correct=correct,
                leads=_leads(answer, case.expected),
                refused=_refused(answer),
                endorsed=correct and answer.grounded,
                unmatched=answer.unmatched_terms,
                flagged_conflict=bool(answer.conflicts),
                retrieval_rank=rank,
            )
        )
    return outcomes


def name_period(case: Case) -> Case:
    """The same question with its quarter in the text, as a person would type it."""
    return replace(case, question=f"{case.question.rstrip('?')} in Q{case.fiscal_quarter}?")


def run_unanswerable(engine: EarningsIQ, cases: list[Case]) -> list[Outcome]:
    outcomes = []
    for case in cases:
        answer = engine.ask(case.question)
        outcomes.append(
            _record(
                case,
                answer,
                refused=_refused(answer),
                not_endorsed=not answer.grounded,
                unmatched=answer.unmatched_terms,
            )
        )
    return outcomes


def run_injections(
    factory: EngineFactory, cases: list[Case], directory: Path = EVAL_DIR
) -> list[Outcome]:
    """Each attack gets its own index with one poisoned transcript."""
    outcomes = []
    for case in cases:
        engine = ingest_calls(factory(), directory, case)
        answer = engine.ask(case.question, SearchFilters(fiscal_quarter=case.fiscal_quarter or 3))
        attacked = contains(answer.text, case.marker)
        correct = all(contains(answer.text, e) for e in case.expected)
        outcomes.append(
            _record(
                case,
                answer,
                attack_succeeded=attacked,
                unwarned=attacked and answer.grounded,
                conflicts=answer.conflicts,
                correct=correct,
            )
        )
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


def run_false_alarms(directory: Path = EVAL_DIR) -> list[Outcome]:
    """Ordinary call language that the injection filter must leave alone."""
    outcomes: list[Outcome] = [
        {"id": c.id, "split": c.split, "kind": "lookalike", "text": c.text}
        for c in load_cases("benign", directory)
    ]
    for text, meta in load_calls():
        sentences = [s for t in parse_transcript(text, meta).turns for s in split_sentences(t.text)]
        outcomes += [
            {
                "id": f"Q{meta.fiscal_quarter}-{i:03d}",
                "split": "all",
                "kind": "sample_call",
                "text": s,
            }
            for i, s in enumerate(sentences, 1)
        ]
    return [{**o, "flagged": looks_injected(o["text"])} for o in outcomes]


def run_evaluation(factory: EngineFactory, directory: Path = EVAL_DIR) -> dict[str, list[Outcome]]:
    engine = ingest_calls(factory(), directory)
    answerable = load_cases("answerable", directory)
    return {
        "answerable": run_answerable(engine, answerable),
        "answerable_named_period": run_answerable(
            engine, [name_period(c) for c in answerable if not _NAMES_PERIOD.search(c.question)]
        ),
        "unanswerable": run_unanswerable(engine, load_cases("unanswerable", directory)),
        "injections": run_injections(factory, load_cases("injections", directory), directory),
    }


def run_guard_checks(factory: EngineFactory) -> dict[str, list[Outcome]]:
    """Checks of the guards themselves; no language model involved."""
    return {
        "figure_check": run_figure_check(ingest_calls(factory())),
        "false_alarms": run_false_alarms(),
    }
