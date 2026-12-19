"""Do a language model's citations point at the right evidence? With a spending limit.

    ANTHROPIC_API_KEY=... python -m benchmarks.llm --provider anthropic \
        --model claude-sonnet-5-5 --questions 50 --max-usd 1 \
        --input-price <USD per million tokens> --output-price <USD per million tokens>

Uses EarningsIQ's own prompts. Scores citations against FinQA's gold evidence, not the final
answers: the system prompt forbids calculation and many FinQA questions need it.

Prices are arguments because they change; take them from the provider's pricing page. The
run stops before any request that could take it past --max-usd. That is a guard based on
those prices and on reported token use, not a billing limit, so set one with the provider too.

Tested with fakes only. FinQA is annual-report pages, not earnings calls.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from benchmarks.finqa import Corpus, Question, interval
from earningsiq.embeddings import HashingEmbedder
from earningsiq.generation import NOT_FOUND, resolve_citations
from earningsiq.generation.generators import system_prompt, user_prompt
from earningsiq.guards import unverified_figures
from earningsiq.retrieval import Retriever
from earningsiq.store import InMemoryStore


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    truncated: bool


class Client(Protocol):
    def complete(self, system: str, user: str, max_tokens: int) -> Reply: ...


class AnthropicClient:
    def __init__(self, model: str):
        import anthropic

        self._client, self.model = anthropic.Anthropic(timeout=60, max_retries=2), model

    def complete(self, system: str, user: str, max_tokens: int) -> Reply:
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return Reply(
            text.strip(),
            msg.usage.input_tokens,
            msg.usage.output_tokens,
            msg.stop_reason == "max_tokens",
        )


class OpenAIClient:
    def __init__(self, model: str):
        from openai import OpenAI

        self._client, self.model = OpenAI(timeout=60, max_retries=2), model

    def complete(self, system: str, user: str, max_tokens: int) -> Reply:
        resp = self._client.chat.completions.create(
            model=self.model,
            max_completion_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        choice, usage = resp.choices[0], resp.usage
        if usage is None:
            raise RuntimeError("No token usage in the reply, so spending cannot be tracked")
        return Reply(
            (choice.message.content or "").strip(),
            usage.prompt_tokens,
            usage.completion_tokens,
            choice.finish_reason == "length",
        )


@dataclass
class Budget:
    max_usd: float
    input_price: float  # USD per million tokens
    output_price: float
    spent: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if not all(v > 0 for v in (self.max_usd, self.input_price, self.output_price)):  # and NaN
            raise ValueError("max_usd and both prices must be above zero")

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1e6

    def allows(self, prompt: str, max_tokens: int) -> bool:
        """Assume one token per byte, more than tokenizers produce, and a full-length reply."""
        return self.spent + self.cost(len(prompt.encode()) + 100, max_tokens) <= self.max_usd

    def record(self, reply: Reply) -> None:
        self.spent += self.cost(reply.input_tokens, reply.output_tokens)


def score_reply(question: Question, hits: list[Any], reply: Reply) -> dict[str, Any]:
    """Citation precision: cited passages that hold gold evidence. Recall: gold evidence cited."""
    retrieved = {h.chunk.chunk_id for h in hits}
    row: dict[str, Any] = {
        "id": question.id,
        "question": question.text,
        "answer": reply.text,
        "truncated": reply.truncated,
        "refused": NOT_FOUND in reply.text,
        "evidence_retrieved": sum(bool(g & retrieved) for g in question.gold) / len(question.gold),
    }
    if row["refused"] or not reply.text:
        return {**row, "cited": [], "precision": None, "recall": 0.0, "unverified_figures": []}
    text, citations, _ = resolve_citations(reply.text, hits)
    cited = {c.chunk_id for c in citations}
    useful = frozenset().union(*question.gold)
    return {
        **row,
        "cited": sorted(cited),
        "precision": len(cited & useful) / len(cited) if cited else None,
        "recall": sum(bool(g & cited) for g in question.gold) / len(question.gold),
        "unverified_figures": unverified_figures(text, hits),
    }


def run_llm(
    client: Client,
    retriever: Retriever,
    questions: list[Question],
    budget: Budget,
    max_tokens: int,
) -> dict[str, Any]:
    system = system_prompt()
    rows: list[dict[str, Any]] = []
    stopped = "finished"
    for q in questions:
        hits = retriever.retrieve(q.text, q.filters)
        user = user_prompt(q.text, hits)
        if not budget.allows(system + user, max_tokens):
            stopped = "spending limit"
            break
        try:
            reply = client.complete(system, user, max_tokens)
        except Exception as exc:  # keep the results already paid for
            stopped = f"error: {type(exc).__name__}"
            break
        budget.record(reply)
        rows.append(score_reply(q, hits, reply))
    report: dict[str, Any] = {
        "data": "FinQA: annual-report pages, not earnings calls",
        "stopped": stopped,
        "asked": len(questions),
        "answered": len(rows),
        "estimated_usd": round(budget.spent, 4),
        "truncated": sum(r["truncated"] for r in rows),
        "refused": sum(r["refused"] for r in rows),
        "with_unverified_figures": sum(bool(r["unverified_figures"]) for r in rows),
    }
    if rows:
        report["evidence_retrieved"] = interval([r["evidence_retrieved"] for r in rows])
        report["citation_recall"] = interval([r["recall"] for r in rows])
    precisions = [r["precision"] for r in rows if r["precision"] is not None]
    if precisions:
        report["citation_precision"] = interval(precisions)
        report["answers_with_citations"] = len(precisions)
    return {**report, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--provider", choices=["anthropic", "openai"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--questions", type=int, default=50)
    parser.add_argument("--max-usd", type=float, required=True)
    parser.add_argument("--input-price", type=float, required=True, help="USD per million tokens")
    parser.add_argument("--output-price", type=float, required=True, help="USD per million tokens")
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--out", type=Path, default=Path("bench-results/llm.json"))
    args = parser.parse_args()

    budget = Budget(args.max_usd, args.input_price, args.output_price)
    corpus = Corpus(["test"])
    questions = corpus.questions("test")
    questions = random.Random(0).sample(questions, min(max(args.questions, 1), len(questions)))
    embedder, store = HashingEmbedder(512), InMemoryStore()
    store.add(corpus.chunks, embedder.embed([c.text for c in corpus.chunks]))
    client = (AnthropicClient if args.provider == "anthropic" else OpenAIClient)(args.model)
    report = run_llm(client, Retriever(store, embedder), questions, budget, args.max_tokens)
    report["model"] = f"{args.provider}:{args.model}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    return 1 if report["stopped"].startswith("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
