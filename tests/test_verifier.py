"""The figure verifier's logic. No dataset is needed; only one test needs lightgbm."""

import json

import numpy as np
import pytest

from earningsiq.guards import unverified_figures
from earningsiq.models import Chunk, ScoredChunk, Section
from earningsiq.verify.features import FEATURES, Idf, figure_features, find_figures, terms
from earningsiq.verify.model import FORMAT, FigureVerifier

PASSAGE = (
    "Total revenue was $412 million, up 24% from last year. "
    "Operating income was $39 million, a margin of 9.5%."
)
IDF = Idf.fit([PASSAGE, "Free cash flow was $27 million.", "We shipped 3,100 units."])


def _hit(text: str) -> ScoredChunk:
    chunk = Chunk("c", "ACME-2026Q3", "ACME", 2026, 3, "Laura Chen", "CFO", Section.QA, 0, text)
    return ScoredChunk(chunk, 1.0)


def _verifier(threshold: float = 0.0) -> FigureVerifier:
    """Scores by word overlap alone, so the logic is tested without a trained model."""
    column = FEATURES.index("proximity")
    return FigureVerifier(lambda rows: rows[:, column], IDF, threshold)


def test_flags_a_real_figure_on_the_wrong_metric():
    answer = "Operating income was $412 million. [1]"
    assert unverified_figures(answer, [_hit(PASSAGE)]) == []  # presence alone is satisfied
    assert _verifier().misattributed_figures(answer, [_hit(PASSAGE)]) == ["$412 million"]


def test_accepts_the_right_figure_however_it_is_written():
    for amount in ("$39 million", "$39M", "$39,000,000"):
        answer = f"Operating income was {amount}. [1]"
        assert _verifier().misattributed_figures(answer, [_hit(PASSAGE)]) == []


def test_leaves_unjudgeable_figures_alone():
    verifier = _verifier(threshold=float("inf"))  # would flag anything it judges
    hits = [_hit(PASSAGE), _hit("Operating income was $412 million.")]
    absent = "Operating income was $987 million. [1]"
    no_rival = "Operating income was $412 million. [2]"
    no_such_source = "Operating income was $412 million. [7]"
    for answer in (absent, no_rival, no_such_source, "", "No figures here. [1]"):
        assert verifier.misattributed_figures(answer, hits) == []


def test_one_supporting_citation_is_enough():
    hits = [_hit(PASSAGE), _hit("Operating income of $412 million compared with $39 million.")]
    answer = "Operating income was $412 million. [1][2]"
    assert _verifier().misattributed_figures(answer, hits) == []
    assert _verifier().misattributed_figures(answer, hits[:1]) == ["$412 million"]


def test_two_ends_of_a_range_do_not_compete():
    passage = _hit("We expect revenue between $440 million and $455 million.")
    answer = "Revenue is expected between $440 million and $455 million. [1]"
    assert _verifier(float("inf")).misattributed_figures(answer, [passage]) == []


def test_features_never_see_the_claimed_value():
    figures = find_figures(PASSAGE)
    rows = []
    for amount in ("$412 million", "$39 million"):
        claim = f"Operating income was {amount} in the quarter"
        span = find_figures(claim)[0]
        rows.append(figure_features(claim, (span.start, span.end), PASSAGE, figures, IDF))
    assert rows[0].shape == (4, len(FEATURES))
    np.testing.assert_array_equal(rows[0], rows[1])


def test_features_handle_empty_input():
    assert figure_features("", None, "", [], IDF).shape == (0, len(FEATURES))
    assert np.isfinite(figure_features("", None, "9.5%", find_figures("9.5%"), IDF)).all()


def test_respectively_is_matched_by_position():
    passage = "Sales were $5 million and $7 million in 2024 and 2025, respectively."
    rows = figure_features("Sales in 2025", None, passage, find_figures(passage), IDF)
    assert rows[:, FEATURES.index("respectively_matches")].tolist() == [0.0, 1.0]


def test_dates_are_not_figures():
    text = "On March 31, 2026 gross margin was 45%"
    assert [f.raw for f in find_figures(text)] == ["45%"]


def test_terms_drop_stop_words_and_numbers():
    assert terms("What was the third quarter's revenue of $5?") == ["q3", "quarter'", "revenue"]


def test_model_file_round_trip(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    x = rng.random((200, len(FEATURES)))
    data = lgb.Dataset(x, label=x[:, FEATURES.index("proximity")])
    params = {"num_threads": 1, "verbosity": -1, "min_data_in_leaf": 5}
    booster = lgb.train(params, data, num_boost_round=5)
    model = {
        "format": FORMAT,
        "features": FEATURES,
        "thresholds": {"strict": -0.5, "loose": 0.0},
        "idf": {"weights": IDF.weights, "default": IDF.default},
        "booster": booster.model_to_string(),
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    assert FigureVerifier.load(path).threshold == -0.5
    loose = FigureVerifier.load(path, "loose")
    claim = "Operating income was $412 million."
    margin = loose.margin(claim, find_figures(claim)[0], PASSAGE)
    assert margin is not None and np.isfinite(margin)
    with pytest.raises(ValueError, match="operating_point"):
        FigureVerifier.load(path, "medium")
    path.write_text(json.dumps({**model, "features": ["old"]}))
    with pytest.raises(ValueError, match="another version"):
        FigureVerifier.load(path)
