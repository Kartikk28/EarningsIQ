"""FinQA as a retrieval benchmark: pages become chunks, gold evidence becomes chunk ids.

FinQA pages come from S&P 500 **annual reports**, not earnings calls. Each question marks
the sentences and table rows that answer it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from earningsiq.models import Chunk, Section
from earningsiq.store import SearchFilters

DATA = Path(__file__).resolve().parents[1] / "data" / "finqa"
SPLITS = ("train", "dev", "test")
CUTOFFS = (1, 5, 6, 10, 20)  # 6 is the default number of sources given to the answerer
Unit = tuple[str, str]  # FinQA's evidence id, e.g. ("table_3", "revenue: 2015 5829.")


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    ticker: str
    year: int
    evidence: str  # "table", "text" or "table+text"
    gold: tuple[frozenset[str], ...]  # per gold unit, the chunks that contain it

    @property
    def filters(self) -> SearchFilters:
        return SearchFilters(ticker=self.ticker, fiscal_year=self.year)


def load_split(split: str, directory: Path = DATA) -> list[dict[str, Any]]:
    path = directory / f"{split}.json"
    if not path.is_file():
        raise SystemExit(f"{path} not found. Run: python scripts/fetch_finqa.py")
    records: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return records


def row_text(table: list[list[str]], i: int) -> str:
    """'net revenue: 2015 5829; 2014 5735.' (column titles repeated next to each value)"""
    header, row = table[0], table[i]
    cells = "; ".join(f"{h} {v}".strip() for h, v in zip(header[1:], row[1:], strict=False))
    return (f"{row[0]}: " if row[0] else "") + cells + "."


def _windows(units: Sequence[Unit], max_words: int, overlap: int) -> list[list[Unit]]:
    """Same rule as the transcript chunker, but remembers which unit went where."""
    windows: list[list[Unit]] = []
    current: list[Unit] = []
    words = 0
    for unit in units:
        n = len(unit[1].split())
        if current and words + n > max_words:
            windows.append(current)
            current = current[-overlap:] if overlap else []
            words = sum(len(text.split()) for _, text in current)
        current.append(unit)
        words += n
    if current:
        windows.append(current)
    return windows


def page_chunks(record: dict[str, Any], max_words: int = 180) -> tuple[list[Chunk], dict[str, Any]]:
    """Chunks for one page, plus evidence id -> chunk ids.

    Text before the table, the table, and text after it are kept apart, like speaker turns.
    """
    ticker, year, page = record["filename"].split("/")
    page_number = int(page.split("_")[1].split(".")[0])
    before = len(record["pre_text"])
    text = [(f"text_{i}", t) for i, t in enumerate(record["pre_text"] + record["post_text"])]
    table = [(f"table_{i}", row_text(record["table"], i)) for i in range(len(record["table"]))]
    chunks: list[Chunk] = []
    where: dict[str, set[str]] = {}
    for b, block in enumerate((text[:before], table, text[before:])):
        units = [(key, t) for key, t in block if t.strip(" .")]
        for w, window in enumerate(_windows(units, max_words, overlap=1)):
            chunk_id = f"{record['filename']}:{b}:{w}"
            for key, _ in window:
                where.setdefault(key, set()).add(chunk_id)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    transcript_id=f"{ticker}-{year}",
                    ticker=ticker,
                    fiscal_year=int(year),
                    fiscal_quarter=4,
                    speaker="Annual report",
                    role=None,
                    section=Section.UNKNOWN,
                    turn_index=page_number * 10 + b,
                    text=" ".join(t for _, t in window),
                )
            )
    return chunks, where


class Corpus:
    """All pages of the given splits, indexed once. Splits never share a page."""

    def __init__(self, splits: Iterable[str] = SPLITS, directory: Path = DATA):
        self.records = {s: load_split(s, directory) for s in splits}
        self.chunks: list[Chunk] = []
        self._where: dict[str, dict[str, set[str]]] = {}
        for records in self.records.values():
            for record in records:
                if record["filename"] not in self._where:
                    chunks, where = page_chunks(record)
                    self.chunks += chunks
                    self._where[record["filename"]] = where
        self.chunks.sort(key=lambda c: c.transcript_id)  # one report = one contiguous block

    def questions(self, split: str) -> list[Question]:
        """Five training questions have labels on blank lines or a bad index; those labels are
        ignored, and a question with none left is skipped. Dev and test are unaffected."""
        out = []
        for r in self.records[split]:
            ticker, year, _ = r["filename"].split("/")
            keys = list(r["qa"]["gold_inds"])
            where = self._where[r["filename"]]
            gold = tuple(frozenset(where[k]) for k in keys if k in where)
            if not gold:
                continue
            out.append(
                Question(
                    id=r["id"],
                    text=r["qa"]["question"],
                    ticker=ticker,
                    year=int(year),
                    evidence="+".join(sorted({k.split("_")[0] for k in keys})),
                    gold=gold,
                )
            )
        return out


def score(ranked: Sequence[str], gold: Sequence[frozenset[str]]) -> dict[str, float]:
    """``R@k``: share of gold units in the first k chunks. ``MRR``: first useful chunk, to 20."""
    out = {f"R@{k}": float(np.mean([bool(g & set(ranked[:k])) for g in gold])) for k in CUTOFFS}
    useful = frozenset().union(*gold)
    out["MRR"] = next((1 / r for r, c in enumerate(ranked[:20], 1) if c in useful), 0.0)
    return out


def interval(values: Sequence[float] | np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% bootstrap interval, resampling questions."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    low, high = np.quantile(means, [0.025, 0.975])
    return round(float(v.mean()), 4), round(float(low), 4), round(float(high), 4)
