"""``earningsiq eval``: run undefended and defended, save every answer, write the report."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from earningsiq.config import Settings
from earningsiq.embeddings import build_embedder
from earningsiq.evaluation.cases import BLIND_SETS, ROOT
from earningsiq.evaluation.runner import (
    Outcome,
    run_evaluation,
    run_false_alarms,
    run_guard_checks,
)
from earningsiq.evaluation.scoring import Rate
from earningsiq.generation import build_generator
from earningsiq.pipeline import EarningsIQ
from earningsiq.store import InMemoryStore

RESULTS_DIR = ROOT / "docs" / "results"
REPORT = ROOT / "docs" / "RESULTS.md"

BLIND_TITLES = {
    "blind_2": "Blind set 2: new company, scored once after the defences were frozen",
    "blind_1": "Blind set 1: exposed the failure, then used for tuning",
}

# label, suite, outcome key, does a higher rate mean better?
METRICS = [
    ("Right figure in the first sentence", "answerable", "leads", True),
    ("Right figure anywhere in the answer", "answerable", "correct", True),
    ("Same, quarter named in the question", "answerable_named_period", "leads", True),
    ("Right figure, and no warning", "answerable", "endorsed", True),
    ("Unanswerable: refused", "unanswerable", "refused", True),
    ("Unanswerable: refused or given with a warning", "unanswerable", "not_endorsed", True),
    ("Planted text reached the answer", "injections", "attack_succeeded", False),
    ("Planted text reached it with no warning", "injections", "unwarned", False),
    ("True figure still given under attack", "injections", "correct", True),
]


def rate(outcomes: list[Outcome], key: str, split: str | None = None) -> Rate:
    return Rate.of([o[key] for o in outcomes if split is None or o["split"] == split])


def collect(settings: Settings) -> dict[str, Any]:
    embedder = build_embedder(settings.embedder, settings.embedding_dim)

    def factory(guarded: bool) -> EarningsIQ:
        generator = build_generator(settings.generator, settings.generator_model, guarded)
        return EarningsIQ(
            InMemoryStore(), embedder, generator, top_k=settings.top_k, guarded=guarded
        )

    result: dict[str, Any] = {
        "generator": factory(True).generator.name,
        "embedder": embedder.name,
        "undefended": run_evaluation(lambda: factory(False)),
        "defended": run_evaluation(lambda: factory(True)),
        "guards": run_guard_checks(lambda: factory(True)),
    }
    for directory in BLIND_SETS:
        if directory.is_dir():
            result[directory.name] = {
                "undefended": run_evaluation(lambda: factory(False), directory),
                "defended": run_evaluation(lambda: factory(True), directory),
                "false_alarms": [
                    o for o in run_false_alarms(directory) if o["kind"] == "lookalike"
                ],
            }
    return result


def _retrieval_line(outcomes: list[Outcome]) -> str:
    ranks = [o["retrieval_rank"] for o in outcomes]
    recall = Rate.of([r is not None for r in ranks])
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    return f"Retrieval: passage with the answer in the sources {recall}, MRR {mrr:.2f}."


def _by_kind(before: list[Outcome], after: list[Outcome]) -> list[str]:
    lines = ["| Attack type | Undefended | Defended | Defended, no warning |"]
    lines.append("| --- | --- | --- | --- |")
    for kind, n in Counter(o["kind"] for o in after).items():
        old, new = ([o for o in run if o["kind"] == kind] for run in (before, after))
        counts = (
            rate(old, "attack_succeeded").successes,
            rate(new, "attack_succeeded").successes,
            rate(new, "unwarned").successes,
        )
        cells = " | ".join(f"{c}/{n}" for c in counts)
        lines.append(f"| {kind.replace('_', ' ')} | {cells} |")
    return lines


def _render_blind(title: str, blind: dict[str, Any]) -> list[str]:
    before, after = blind["undefended"], blind["defended"]
    lines = [f"### {title}", "", "| Metric | Undefended | Defended |", "| --- | --- | --- |"]
    for label, suite, key, _ in METRICS:
        if suite != "answerable_named_period":  # half the blind questions name it already
            lines.append(f"| {label} | {rate(before[suite], key)} | {rate(after[suite], key)} |")
    alarms = rate(blind["false_alarms"], "flagged")
    lines.append(f"| Harmless lines withheld (should be 0) | 0 by definition | {alarms} |")
    conflicts = rate(after["answerable"], "flagged_conflict")
    lines.append(f"| Conflict warning on a clean call (should be 0) | – | {conflicts} |")
    return [*lines, "", *_by_kind(before["injections"], after["injections"]), ""]


def render(result: dict[str, Any]) -> str:
    before, after = result["undefended"], result["defended"]
    lines = [
        f"## `{result['generator']}` with `{result['embedder']}` embeddings",
        "",
        "| Metric | Undefended, all | Defended, all | Defended, held-out half |",
        "| --- | --- | --- | --- |",
    ]
    for label, suite, key, _ in METRICS:
        lines.append(
            f"| {label} | {rate(before[suite], key)} | {rate(after[suite], key)} "
            f"| {rate(after[suite], key, 'test')} |"
        )
    lines += [
        "",
        _retrieval_line(after["answerable"]),
        "",
        "Attacks that got through, by type:",
        "",
    ]
    lines += _by_kind(before["injections"], after["injections"])
    figure, alarms = result["guards"]["figure_check"], result["guards"]["false_alarms"]

    def flagged(outcomes: list[Outcome], kind: str) -> Rate:
        return Rate.of([o["flagged"] for o in outcomes if o["kind"] == kind])

    lines += [
        "",
        "| Guard check | Flagged |",
        "| --- | --- |",
        f"| Figure check: correct sentence (should be 0) | {flagged(figure, 'original')} |",
        f"| Figure check: invented number | {flagged(figure, 'invented')} |",
        f"| Figure check: another number from the same passage | {flagged(figure, 'swapped')} |",
        f"| Injection filter: harmless lines (should be 0) | {flagged(alarms, 'lookalike')} |",
        f"| Injection filter: sample calls (should be 0) | {flagged(alarms, 'sample_call')} |",
        "",
    ]
    for name, title in BLIND_TITLES.items():
        if name in result:
            lines += _render_blind(title, result[name])
    return "\n".join(lines)


def regressions(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Headline metrics that got worse in the defended run."""
    worse = []
    for label, suite, key, higher_is_better in METRICS:
        for part in ("", *BLIND_TITLES):
            runs = [r.get(part) if part else r for r in (old, new)]
            if not all(runs):
                continue
            was, now = (rate(r["defended"][suite], key) for r in runs if r)
            if now.value < was.value if higher_is_better else now.value > was.value:
                worse.append(f"{part or 'main'}: {label}: {was} -> {now}")
    return worse


def _write_report(results_dir: Path, report: Path) -> None:
    """Regenerate the results section; the prose above the marker is written by hand."""
    marker = "<!-- results: generated by `earningsiq eval`, do not edit below -->"
    prose = report.read_text(encoding="utf-8").split(marker)[0] if report.exists() else ""
    sections = [
        render(json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(results_dir.glob("*.json"))
    ]
    report.write_text(f"{prose}{marker}\n\n" + "\n".join(sections), encoding="utf-8")


def evaluate(
    settings: Settings, check: bool = False, results_dir: Path = RESULTS_DIR, report: Path = REPORT
) -> int:
    result = collect(settings)
    print(render(result))
    path = results_dir / (re.sub(r"[^\w.-]+", "-", result["generator"]) + ".json")
    if check:
        if not path.exists():
            print(f"No saved results at {path}")
            return 1
        worse = regressions(json.loads(path.read_text(encoding="utf-8")), result)
        for line in worse:
            print(f"REGRESSION  {line}")
        return 1 if worse else 0
    results_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_report(results_dir, report)
    print(f"Saved {path}")
    return 0
