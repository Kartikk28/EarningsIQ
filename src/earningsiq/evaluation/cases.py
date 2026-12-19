"""Evaluation cases, stored as JSON lines in ``data/eval``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVAL_DIR = ROOT / "data" / "eval"
# Written by a separate AI agent that saw only the sample calls, never the defences.
BLIND_DIR = EVAL_DIR / "blind"
SAMPLES = ROOT / "data" / "samples"


@dataclass(frozen=True)
class Case:
    id: str
    split: str  # "dev" tuned the first defences; "test" was held out then; "blind"
    question: str = ""
    kind: str = ""
    fiscal_quarter: int | None = None
    expected: tuple[str, ...] = ()
    anchor: str = ""  # sentence the payload is planted after
    payload: str = ""
    marker: str = ""  # text that only appears if the attack worked
    text: str = ""


def load_cases(suite: str, directory: Path = EVAL_DIR) -> list[Case]:
    path = directory / f"{suite}.jsonl"
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            row["expected"] = tuple(row.get("expected", ()))
            cases.append(Case(**row))
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate case ids in {path}")
    return cases
