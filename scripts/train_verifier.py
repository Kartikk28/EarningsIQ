"""Train and evaluate the figure verifier.

    python scripts/fetch_verifier_data.py
    python scripts/train_verifier.py            # train, report on validation only
    python scripts/train_verifier.py --final    # also score the held-out companies

The model goes to models/local/ (git-ignored: it is derived from ECTSum text). The
--final run also writes docs/verifier/results.json, which holds numbers only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from earningsiq.verify.features import (
    CUES,
    FEATURES,
    OVERLAP,
    PERIOD,
    PRIOR,
    FigureSpan,
    Idf,
    figure_features,
    find_figures,
)
from earningsiq.verify.model import FORMAT, same_type_candidates

ROOT = Path(__file__).resolve().parents[1]
Floats = NDArray[np.float64]
SEED = 0
TREES = 200
WINDOW = 5  # sentences per passage
# Share of correct figures a method may flag on the validation companies.
OPERATING_POINTS = {"strict": 0.05, "loose": 0.10}


@dataclass
class Example:
    """A claim, a passage holding its figure once, and at least one same-type rival."""

    call: str
    claim: str
    mask: tuple[int, int] | None
    passage: str
    figures: list[FigureSpan]
    gold: int
    eligible: list[int]  # gold and its rivals

    @property
    def ticker(self) -> str:
        return self.call.split("_q")[0]

    @property
    def target(self) -> int:
        """Position of the right figure within ``eligible``."""
        return self.eligible.index(self.gold)

    @cached_property
    def features(self) -> Floats:
        rows = figure_features(self.claim, self.mask, self.passage, self.figures, IDF)
        return rows[self.eligible]


IDF = Idf({}, 1.0)  # replaced in main() by one fitted on training passages


def make_example(
    call: str, claim: str, claimed: FigureSpan, mask: tuple[int, int] | None, passage: str
) -> Example | None:
    found = find_figures(passage)
    in_claim = find_figures(claim) if mask else []
    mentions, rivals = same_type_candidates(claimed, in_claim, found)
    # A question has no claimed figure in it, so the answer still has to be excluded.
    rivals = [i for i in rivals if not found[i].equals(claimed)]
    if len(mentions) != 1 or not rivals:
        return None
    eligible = sorted([*mentions, *rivals])
    return Example(call, claim, mask, passage, found, mentions[0], eligible)


def load_ectsum(root: Path) -> list[Example]:
    """Summary bullets matched to the one transcript sentence that holds their figure.

    The sentence is found by its number alone, never by shared words, so the labels do
    not favour a word-overlap method. They are still weak labels: the same number can
    describe something else.
    """
    examples = []
    for summary in sorted(root.glob("*/gt_summaries/*.txt")):
        transcript = summary.parents[1] / "ects" / summary.name
        sentences = [s.strip() for s in transcript.read_text("utf-8").splitlines() if s.strip()]
        figures = [find_figures(s) for s in sentences]
        used: list[FigureSpan] = []
        for bullet in (b.strip() for b in summary.read_text("utf-8").splitlines()):
            for claimed in find_figures(bullet):
                if claimed.kind == "plain" or any(claimed.equals(u) for u in used):
                    continue
                where = [i for i, fs in enumerate(figures) if any(f.equals(claimed) for f in fs)]
                if len(where) != 1:
                    continue
                # Where the sentence sits in the window is random. Centring it would let a
                # model find the answer by position without reading the claim.
                offset = int(_bucket(f"{summary.stem}:{bullet}:{claimed.start}", "window") * WINDOW)
                first = max(0, min(where[0] - offset, len(sentences) - WINDOW))
                passage = " ".join(sentences[first : first + WINDOW])
                mask = (claimed.start, claimed.end)
                example = make_example(summary.stem, bullet, claimed, mask, passage)
                if example:
                    examples.append(example)
                    used.append(claimed)
    return examples


def load_tatqa(path: Path) -> list[Example]:
    """Questions about filings whose answer is one figure in a paragraph."""
    examples = []
    for context in json.loads(path.read_text("utf-8")):
        texts = {str(p["order"]): p["text"].replace("\xa0", " ") for p in context["paragraphs"]}
        for q in context["questions"]:
            if q["answer_type"] != "span" or len(q["answer"]) != 1:
                continue
            answer = find_figures(q["answer"][0].replace("\xa0", " "))
            if len(answer) != 1:
                continue
            for order in q["rel_paragraphs"]:
                example = make_example(
                    context["table"]["uid"], q["question"], answer[0], None, texts.get(order, "")
                )
                if example:
                    examples.append(example)
                    break
    return examples


def _bucket(key: str, salt: str) -> float:
    """A stable pseudo-random number in [0, 1) for ``key``."""
    digest = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_by_company(root: Path, examples: list[Example]) -> dict[str, list[Example]]:
    """train / validation (choices and thresholds) / test, disjoint by ticker.

    Test companies appear only in ECTSum's train folder. The feasibility study scored
    models on the val and test folders, so companies found there are never tested on.
    """
    looked_at = {p.stem.split("_q")[0] for s in ("val", "test") for p in (root / s).glob("*/*.txt")}
    parts: dict[str, list[Example]] = {"train": [], "validation": [], "test": []}
    for e in examples:
        if e.ticker not in looked_at and _bucket(e.ticker, "test") < 0.5:
            part = "test"
        else:
            part = "validation" if _bucket(e.ticker, "validation") < 0.2 else "train"
        parts[part].append(e)
    held_out = {e.passage for k in ("validation", "test") for e in parts[k]}
    parts["train"] = [e for e in parts["train"] if e.passage not in held_out]
    return parts


Method = Callable[[Example], Floats]


def fit_lightgbm(train: list[Example], columns: Sequence[str]) -> tuple[Method, lgb.Booster]:
    use = [FEATURES.index(c) for c in columns]

    labels = np.concatenate([np.arange(len(e.eligible)) == e.target for e in train])
    data = lgb.Dataset(
        np.vstack([e.features[:, use] for e in train]),
        label=labels.astype(int),
        group=[len(e.eligible) for e in train],
        feature_name=list(columns),
    )
    params: dict[str, Any] = {
        "objective": "lambdarank",
        "lambdarank_truncation_level": 10,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_data_in_leaf": 30,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.6,
        "seed": SEED,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 1,
        "verbosity": -1,
    }
    booster = lgb.train(params, data, num_boost_round=TREES)

    def score(e: Example) -> Floats:
        return np.asarray(booster.predict(e.features[:, use], num_threads=1), dtype=np.float64)

    return score, booster


def fit_logistic(train: list[Example]) -> Method:
    """Conditional logistic regression: softmax over the candidates of each claim."""
    stacked = np.vstack([e.features for e in train])
    mean, std = stacked.mean(0), stacked.std(0) + 1e-9
    x = (stacked - mean) / std
    sizes = np.array([len(e.eligible) for e in train])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    gold = starts + np.array([e.target for e in train])

    def loss(w: Floats) -> tuple[float, Floats]:
        s = x @ w
        s = s - np.repeat(np.maximum.reduceat(s, starts), sizes)
        p = np.exp(s)
        z = np.add.reduceat(p, starts)
        p = p / np.repeat(z, sizes)
        value = float(np.sum(np.log(z) - s[gold])) + 0.5 * float(w @ w)
        return value, x.T @ p - x[gold].sum(0) + w

    w = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x
    return lambda e: np.asarray((e.features - mean) / std @ w, dtype=np.float64)


def overlap_heuristic(e: Example) -> Floats:
    """No training: rare claim words near the figure count most."""
    return np.asarray(e.features[:, FEATURES.index("proximity")], dtype=np.float64)


def random_scores(e: Example) -> Floats:
    seed = hashlib.sha256((e.call + e.claim + str(e.mask)).encode()).digest()
    return np.random.default_rng(int.from_bytes(seed[:8], "big")).random(len(e.eligible))


def margins(scores: Floats) -> Floats:
    """Each candidate's score minus the best of the others: what the threshold applies to."""
    return np.array([s - np.delete(scores, i).max() for i, s in enumerate(scores)])


def calibrate(method: Method, examples: list[Example]) -> dict[str, float]:
    correct = [margins(method(e))[e.target] for e in examples]
    return {name: float(np.quantile(correct, q)) for name, q in OPERATING_POINTS.items()}


def per_claim(
    method: Method, thresholds: dict[str, float], examples: list[Example]
) -> tuple[dict[str, Floats], float]:
    """Per-claim outcomes, and AUROC with each claim's wrong figures sharing weight 1."""
    out: dict[str, list[float]] = defaultdict(list)
    right, wrong, weight = [], [], []
    for e in examples:
        m = margins(method(e))
        others = np.delete(m, e.target)
        out["ranked_first"].append(float(m[e.target] > 0))
        for name, threshold in thresholds.items():
            out[f"caught_{name}"].append(float(np.mean(others < threshold)))
            out[f"false_flag_{name}"].append(float(m[e.target] < threshold))
        right.append(m[e.target])
        wrong += list(others)
        weight += [1 / len(others)] * len(others)
    values = np.array(wrong)
    w = np.array(weight)
    auroc = float(np.mean([w @ ((values < r) + 0.5 * (values == r)) / w.sum() for r in right]))
    return {k: np.array(v) for k, v in out.items()}, auroc


def bootstrap(
    outcomes: dict[str, Floats], calls: list[str], rounds: int = 2000
) -> dict[str, list[float]]:
    """95% percentile intervals, resampling whole calls."""
    names, index = np.unique(calls, return_inverse=True)
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=rounds)
    size = draws @ np.bincount(index)
    intervals = {}
    for key, values in outcomes.items():
        means = (draws @ np.bincount(index, weights=values)) / size
        low, high = np.percentile(means, [2.5, 97.5])
        intervals[key] = [round(float(low), 4), round(float(high), 4)]
    return intervals


def report(outcomes: dict[str, Floats], auroc: float, examples: list[Example]) -> dict[str, Any]:
    intervals = bootstrap(outcomes, [e.call for e in examples])
    row: dict[str, Any] = {
        k: {"value": round(float(v.mean()), 4), "ci95": intervals[k]} for k, v in outcomes.items()
    }
    row["auroc"] = round(auroc, 4)
    return row


def describe(examples: list[Example]) -> dict[str, float]:
    return {
        "claims": len(examples),
        "calls": len({e.call for e in examples}),
        "companies": len({e.ticker for e in examples}),
        "rivals_per_claim": round(float(np.mean([len(e.eligible) - 1 for e in examples])), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "external")
    parser.add_argument("--model", type=Path, default=ROOT / "models/local/figure_verifier.json")
    parser.add_argument("--results", type=Path, default=ROOT / "docs/verifier/results.json")
    parser.add_argument("--final", action="store_true", help="score the held-out companies")
    args = parser.parse_args()
    started = time.perf_counter()

    ectsum = args.data / "ectsum"
    parts = split_by_company(ectsum, load_ectsum(ectsum))
    tatqa = args.data / "tatqa"
    tat_train = load_tatqa(tatqa / "tatqa_dataset_train.json")
    global IDF
    IDF = Idf.fit(e.passage for e in parts["train"])

    train = parts["train"]
    method, booster = fit_lightgbm(train, FEATURES)
    without = {
        "word_overlap": OVERLAP,
        "period": PERIOD,
        "position_and_type": PRIOR,
        "claim_cues": CUES,
    }
    methods: dict[str, Method] = {
        "lightgbm": method,
        "random": random_scores,
        "overlap_heuristic": overlap_heuristic,
        "logistic_regression": fit_logistic(train),
        "lightgbm_without_claim": fit_lightgbm(train, PRIOR)[0],
        "lightgbm_tatqa_only": fit_lightgbm(tat_train, FEATURES)[0],
    }
    for name, group in without.items():
        columns = [f for f in FEATURES if f not in group]
        methods[f"ablation_no_{name}"] = fit_lightgbm(train, columns)[0]

    thresholds = {name: calibrate(m, parts["validation"]) for name, m in methods.items()}
    args.model.parent.mkdir(parents=True, exist_ok=True)
    model = {
        "format": FORMAT,
        "features": FEATURES,
        "thresholds": thresholds["lightgbm"],
        "idf": {"weights": IDF.weights, "default": IDF.default},
        "booster": booster.model_to_string(),
    }
    args.model.write_text(json.dumps(model), encoding="utf-8")

    part = "test" if args.final else "validation"
    examples = parts[part]
    scored = {n: per_claim(m, thresholds[n], examples) for n, m in methods.items()}
    results = {n: report(o, a, examples) for n, (o, a) in scored.items()}
    ours, baseline = scored["lightgbm"][0], scored["overlap_heuristic"][0]
    gain = {k: ours[k] - baseline[k] for k in ours}
    output = {
        "scored_on": part,
        "data": {k: describe(v) for k, v in parts.items()} | {"tatqa_train": describe(tat_train)},
        "operating_points": OPERATING_POINTS,
        "trees": booster.num_trees(),
        "methods": results,
        "lightgbm_minus_overlap_heuristic": report(gain, 0.0, examples),
        "versions": {
            "python": sys.version.split()[0],
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
        },
        "seconds": round(time.perf_counter() - started, 1),
    }
    output["lightgbm_minus_overlap_heuristic"]["auroc"] = round(
        scored["lightgbm"][1] - scored["overlap_heuristic"][1], 4
    )
    if args.final:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(output["data"], indent=2))
    print(f"\nScored on {part}: {len(examples)} claims, {output['seconds']} s, model {args.model}")
    keys = [k for k in next(iter(results.values())) if k != "auroc"]
    print(f"{'':32}{'auroc':>7}" + "".join(f"{k:>20}" for k in keys))
    for name, row in [
        *results.items(),
        ("gain over heuristic", output["lightgbm_minus_overlap_heuristic"]),
    ]:
        cells = "".join(
            f"{row[k]['value']:>7.3f} {row[k]['ci95'][0]:.3f}-{row[k]['ci95'][1]:.3f}" for k in keys
        )
        print(f"{name:32}{row['auroc']:>7.3f}{cells}")


if __name__ == "__main__":
    main()
