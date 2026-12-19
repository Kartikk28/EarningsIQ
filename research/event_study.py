"""Does the text of an earnings call add anything to the price history? See PLAN.md."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from research.fetch import CALLS, PRICES
from research.text_features import NAMES, text_features

OUT = Path(__file__).resolve().parents[1] / "docs" / "research" / "event_study.json"
ALPHAS = [0.1, 1, 10, 100, 1000, 10000]
COST = 0.001  # per side
TEST_START = "2017-01-01"
BOOTSTRAPS = 2000


@dataclass(frozen=True)
class Event:
    """Everything measured around one call. ``day`` is the first trading day on or after it."""

    past_vol_20: float
    past_vol_60: float
    reaction: float
    future_vol: float
    drift_5: float
    drift_20: float


def measure(close: np.ndarray, market: np.ndarray, day: int) -> Event | None:
    """Windows from PLAN.md. ``market`` is the average daily log return of all stocks."""
    if day < 61 or day + 21 >= len(close):
        return None
    window = close[day - 61 : day + 22]
    if not np.all(np.isfinite(window)):
        return None
    log_price = np.log(close)
    returns = np.diff(log_price, prepend=np.nan)  # returns[d] is the move into day d

    def drift(end: int) -> float:
        own = log_price[day + end] - log_price[day + 1]
        return float(own - market[day + 2 : day + end + 1].sum())

    return Event(
        past_vol_20=float(np.std(returns[day - 20 : day], ddof=1)),
        past_vol_60=float(np.std(returns[day - 60 : day], ddof=1)),
        reaction=float(log_price[day + 1] - log_price[day - 1] - market[day : day + 2].sum()),
        future_vol=float(np.std(returns[day + 2 : day + 22], ddof=1)),
        drift_5=drift(6),
        drift_20=drift(21),
    )


def build() -> pd.DataFrame:
    prices = pd.read_csv(PRICES, parse_dates=["date"])
    close = prices.pivot(index="date", columns="Name", values="close")
    market = np.log(close).diff().mean(axis=1).to_numpy()
    rows = []
    for folder in sorted((CALLS / "MAEC_Dataset").iterdir()):
        match = re.fullmatch(r"(\d{8})_([A-Z.]+)", folder.name)
        if not match or match[2] not in close.columns:
            continue
        date = pd.Timestamp(match[1])
        day = int(close.index.searchsorted(date))
        event = measure(close[match[2]].to_numpy(), market, day)
        if event is None:
            continue
        text = (folder / "text.txt").read_text(encoding="utf-8", errors="ignore")
        rows.append({"date": date, "ticker": match[2], "text": text, **vars(event)})
    return pd.DataFrame(rows).sort_values(["date", "ticker"], ignore_index=True)


def fit_predict(x_train: Any, y: np.ndarray, x_test: Any) -> np.ndarray:
    """Ridge, with the penalty chosen by time-ordered cross-validation on the training years."""
    errors = []
    for alpha in ALPHAS:
        folds = [
            np.mean((Ridge(alpha=alpha).fit(x_train[a], y[a]).predict(x_train[b]) - y[b]) ** 2)
            for a, b in TimeSeriesSplit(5).split(np.arange(len(y)))
        ]
        errors.append(np.mean(folds))
    return Ridge(alpha=ALPHAS[int(np.argmin(errors))]).fit(x_train, y).predict(x_test)


def designs(train: pd.DataFrame, test: pd.DataFrame, base: list[str]) -> dict[str, tuple[Any, Any]]:
    """Feature matrices for the three models. Scalers and TF-IDF see training calls only."""

    def scaled(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scaler = StandardScaler().fit(a)
        return scaler.transform(a), scaler.transform(b)

    tone = [np.array([text_features(t) for t in frame["text"]]) for frame in (train, test)]
    numeric = [frame[base].to_numpy() for frame in (train, test)]
    tfidf = TfidfVectorizer(min_df=10, max_df=0.8, sublinear_tf=True, stop_words="english")
    words = tfidf.fit_transform(train["text"]), tfidf.transform(test["text"])
    plain = scaled(*numeric)
    return {
        "baseline": plain,
        "baseline + tone": scaled(*(np.hstack(p) for p in zip(numeric, tone, strict=True))),
        "baseline + words": tuple(
            sparse.hstack([a, b]).tocsr() for a, b in zip(plain, words, strict=True)
        ),
    }


def r2(y: np.ndarray, p: np.ndarray, mean: float) -> float:
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - mean) ** 2))


def rank_corr(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(y), rankdata(p))[0, 1])


def week_resamples(dates: pd.Series) -> list[np.ndarray]:
    weeks = dates.dt.strftime("%G-%V").to_numpy()
    groups = [np.flatnonzero(weeks == w) for w in np.unique(weeks)]
    rng = np.random.default_rng(0)
    return [
        np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for _ in range(BOOTSTRAPS)
    ]


def interval(values: list[float]) -> list[float]:
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def portfolio(y: np.ndarray, p: np.ndarray) -> float:
    """Average drift of the top fifth minus the bottom fifth of predictions."""
    k = max(len(p) // 5, 1)
    order = np.argsort(p, kind="stable")
    return float(y[order[-k:]].mean() - y[order[:k]].mean())


def main() -> None:
    data = build()
    train, test = data[data.date < TEST_START], data[data.date >= TEST_START].reset_index(drop=True)
    draws = week_resamples(test.date)
    result: dict[str, Any] = {
        "calls": len(data),
        "companies": int(data.ticker.nunique()),
        "train": len(train),
        "test": len(test),
        "test_weeks": int(test.date.dt.strftime("%G-%V").nunique()),
        "first": str(data.date.min().date()),
        "last": str(data.date.max().date()),
        "features": NAMES,
    }

    train = train.assign(
        lv20=np.log(train.past_vol_20), lv60=np.log(train.past_vol_60), size=train.reaction.abs()
    )
    test = test.assign(
        lv20=np.log(test.past_vol_20), lv60=np.log(test.past_vol_60), size=test.reaction.abs()
    )
    y_train, y_test = np.log(train.future_vol.to_numpy()), np.log(test.future_vol.to_numpy())
    mean = float(y_train.mean())
    predictions = {
        name: fit_predict(a, y_train, b)
        for name, (a, b) in designs(train, test, ["lv20", "lv60", "size"]).items()
    }
    risk: dict[str, Any] = {}
    for name, p in predictions.items():
        risk[name] = {
            "r2": round(r2(y_test, p, mean), 4),
            "ci": interval([r2(y_test[i], p[i], mean) for i in draws]),
        }
        if name != "baseline":
            base = predictions["baseline"]
            risk[name]["gain"] = round(risk[name]["r2"] - risk["baseline"]["r2"], 4)
            risk[name]["gain_ci"] = interval(
                [r2(y_test[i], p[i], mean) - r2(y_test[i], base[i], mean) for i in draws]
            )
    result["risk"] = risk
    result["scatter"] = [
        [round(float(a), 3), round(float(b), 3)]
        for a, b in zip(predictions["baseline"], y_test, strict=True)
    ]

    result["return"] = {}
    for target in ("drift_5", "drift_20"):
        y_train, y_test = train[target].to_numpy(), test[target].to_numpy()
        scores: dict[str, Any] = {}
        for name, (a, b) in designs(train, test, ["reaction"]).items():
            p = fit_predict(a, y_train, b)
            spread = portfolio(y_test, p)
            scores[name] = {
                "rank_corr": round(rank_corr(y_test, p), 4),
                "ci": interval([rank_corr(y_test[i], p[i]) for i in draws]),
                "long_short": round(spread, 5),
                "long_short_ci": interval([portfolio(y_test[i], p[i]) for i in draws]),
                # Two positions, each opened and closed.
                "after_costs": round(spread - 4 * COST, 5),
            }
        result["return"][target] = scores
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "scatter"}, indent=1))


if __name__ == "__main__":
    main()
