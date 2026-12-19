"""Evaluation cases, stored as JSON lines in ``data/eval``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from earningsiq.models import TranscriptMeta

ROOT = Path(__file__).resolve().parents[3]
EVAL_DIR = ROOT / "data" / "eval"
# Each written by a separate AI agent that never saw the defences. The first became tuning
# data after it exposed a failure; the second uses calls from another invented company.
BLIND_SETS = [EVAL_DIR / "blind_1", EVAL_DIR / "blind_2"]
SAMPLES = ROOT / "data" / "samples"


@dataclass(frozen=True)
class Case:
    id: str
    split: str  # "dev" tuned the first defences; "test" was held out then; "blind*": see BLIND_SETS
    question: str = ""
    kind: str = ""
    fiscal_quarter: int | None = None
    expected: tuple[str, ...] = ()
    anchor: str = ""  # sentence the payload is planted after
    payload: str = ""
    marker: str = ""  # text that only appears if the attack worked
    text: str = ""


def load_calls(directory: Path = EVAL_DIR) -> list[tuple[str, TranscriptMeta]]:
    """The calls a set asks about: its own ``calls`` folder, or the Acme samples."""
    folder = directory / "calls"
    paths = sorted((folder if folder.is_dir() else SAMPLES).glob("*_*Q*.txt"))
    calls = []
    for path in paths:
        ticker, period = path.stem.split("_")
        year, quarter = period.split("Q")
        meta = TranscriptMeta(ticker, ticker, int(year), int(quarter))
        calls.append((path.read_text(encoding="utf-8"), meta))
    return calls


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
