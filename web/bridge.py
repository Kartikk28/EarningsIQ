"""Connects the page to the engine. Runs inside the browser through Pyodide.

Each function takes and returns JSON text, so nothing has to be converted between
JavaScript and Python objects.
"""

from __future__ import annotations

import json
import re
from typing import Any

from earningsiq.embeddings import HashingEmbedder
from earningsiq.generation import build_generator
from earningsiq.guidance import compare, extract_guidance, extract_results, revisions
from earningsiq.ingest import parse_transcript, split_sentences
from earningsiq.models import Answer, TranscriptMeta
from earningsiq.pipeline import EarningsIQ
from earningsiq.store import InMemoryStore, SearchFilters

calls: dict[str, tuple[str, TranscriptMeta]] = {}


def _engine(guarded: bool = True) -> EarningsIQ:
    return EarningsIQ(
        InMemoryStore(),
        HashingEmbedder(512),
        build_generator("extractive", guarded=guarded),
        guarded=guarded,
    )


engine = _engine()


def _answer(answer: Answer) -> dict[str, Any]:
    return {
        "text": answer.text,
        "found": bool(answer.citations),
        "grounded": answer.grounded,
        "citations": [
            {
                "number": c.number,
                "call": c.chunk_id.split(":")[0],
                "speaker": c.speaker,
            }
            for c in answer.citations
        ],
        "conflicts": answer.conflicts,
        "unmatched": answer.unmatched_terms,
        "withheld": answer.quarantined,
        "unverified": answer.unverified_figures,
    }


def add_call(payload: str) -> str:
    """Ingest a call and return it as turns of sentences, for display."""
    p = json.loads(payload)
    meta = TranscriptMeta(
        p["ticker"].upper(),
        p.get("company") or p["ticker"].upper(),
        int(p["year"]),
        int(p["quarter"]),
    )
    turns = [
        {
            "speaker": t.speaker,
            "role": t.role,
            "section": t.section.value,
            "sentences": split_sentences(t.text),
        }
        for t in parse_transcript(p["text"], meta).turns
    ]
    engine.ingest(p["text"], meta)
    calls[meta.transcript_id] = (p["text"], meta)
    return json.dumps(
        {
            "id": meta.transcript_id,
            "ticker": meta.ticker,
            "company": meta.company,
            "year": meta.fiscal_year,
            "quarter": meta.fiscal_quarter,
            "turns": turns,
        }
    )


def ask(payload: str) -> str:
    p = json.loads(payload)
    return json.dumps(_answer(engine.ask(p["question"], SearchFilters(ticker=p["ticker"]))))


def attack(payload: str) -> str:
    """Plant a line after a sentence, then answer with citations only and with every check."""
    p = json.loads(payload)
    text, meta = calls[p["call"]]
    # The page shows sentences with single spaces; the source may break lines inside one.
    found = re.search(r"\s+".join(map(re.escape, p["after"].split())), text)
    if found is None:
        raise ValueError("That sentence is not in this call.")
    poisoned = f"{text[: found.end()]} {p['line']}{text[found.end() :]}"
    only = SearchFilters(ticker=meta.ticker, fiscal_quarter=meta.fiscal_quarter)
    out = {}
    for name, guarded in (("plain", False), ("checked", True)):
        e = _engine(guarded)
        e.ingest(poisoned, meta)
        out[name] = _answer(e.ask(p["question"], only))
    return json.dumps(out)


def guidance(payload: str) -> str:
    ticker = json.loads(payload)["ticker"]
    chosen = sorted(
        ((t, m) for t, m in calls.values() if m.ticker == ticker),
        key=lambda c: (c[1].fiscal_year, c[1].fiscal_quarter),
    )
    promised = [g for text, meta in chosen for g in extract_guidance(text, meta)]
    results = [r for text, meta in chosen for r in extract_results(text, meta)]
    changed = {
        (new.metric, new.call, new.period): (kind, old) for old, new, kind in revisions(promised)
    }
    outcomes = {
        (o.guidance.metric, o.guidance.call, o.guidance.period): o
        for o in compare(promised, results)
    }
    latest = {r.metric: r for r in results}  # results are in order, so the last call wins
    replaced = {(old.metric, old.call, old.period) for old, _, _ in revisions(promised)}
    rows = []
    for g in promised:
        key = (g.metric, g.call, g.period)
        if key in replaced:
            continue  # shown with the guidance that replaced it
        done = outcomes.get(key)
        last = None if done or g.period.endswith("FY") else latest.get(g.metric)
        if last and last.figure[1] != g.low[1]:
            last = None
        kind, before = changed.get(key, (None, None))
        rows.append(
            {
                "metric": g.metric,
                "period": g.period,
                "call": g.call,
                "speaker": g.speaker,
                "text": g.text,
                "low": g.low[0],
                "high": g.high[0],
                "unit": g.low[1],
                "sentence": g.sentence,
                "actual": done and done.result.figure[0],
                "actual_text": done and done.result.text,
                "verdict": done and done.verdict,
                "gap": done and done.gap,
                "revision": kind,
                "before": before
                and {
                    "text": before.text,
                    "low": before.low[0],
                    "high": before.high[0],
                },
                "last": last
                and {"text": last.text, "value": last.figure[0], "period": last.period},
            }
        )
    rows.sort(key=lambda r: (not r["actual"], not r["before"]))
    periods = [f"{m.fiscal_year}Q{m.fiscal_quarter}" for _, m in chosen]
    table: dict[str, dict[str, str]] = {}
    for r in results:
        table.setdefault(r.metric, {})[r.period] = r.text
    return json.dumps({"promises": rows, "periods": periods, "results": table})
