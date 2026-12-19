import pytest

from earningsiq.guidance import compare, extract_guidance, extract_results, revisions
from earningsiq.models import TranscriptMeta

Q2, Q3 = (TranscriptMeta("ACME", "Acme", 2026, q) for q in (2, 3))


def _call(line, meta=Q2, role="CFO"):
    return extract_guidance(f"Laura Chen -- {role}\n{line}", meta)


def test_acme_beat_its_guidance_and_raised_the_year(q2_text, q3_text):
    guidance = extract_guidance(q2_text, Q2) + extract_guidance(q3_text, Q3)
    results = extract_results(q2_text, Q2) + extract_results(q3_text, Q3)
    (outcome,) = compare(guidance, results)
    assert (outcome.guidance.text, outcome.result.text) == (
        "$395 million to $405 million",
        "$412 million",
    )
    assert outcome.verdict == "above" and outcome.gap == pytest.approx(0.03)
    ((old, new, change),) = revisions(guidance)
    assert (old.period, change) == ("2026FY", "raised")
    assert new.text == "$1.58 billion to $1.595 billion"


def test_two_metrics_in_one_sentence():
    line = "For Q3 we expect revenue between $440 million and $455 million and gross margin of 46%."
    assert [(g.metric, g.text) for g in _call(line)] == [
        ("revenue", "$440 million to $455 million"),
        ("gross margin", "46%"),
    ]


@pytest.mark.parametrize(
    "line, period",
    [
        ("We expect third quarter revenue of $400 million.", "2026Q3"),
        ("For Q1 we expect revenue of $400 million.", "2027Q1"),
        ("For the full year we expect revenue of $1.5 billion.", "2026FY"),
        ("For full fiscal year 2027 we expect revenue of $2 billion.", "2027FY"),
    ],
)
def test_period(line, period):
    assert [g.period for g in _call(line)] == [period]


@pytest.mark.parametrize(
    "line",
    [
        "Our long-term gross margin target is 50%.",
        "We expect revenue to grow nicely in Q3.",
        "Revenue was $371 million in Q2.",
        "We expect revenue of $400 million.",  # no period given
    ],
)
def test_not_guidance(line):
    assert _call(line) == []


def test_an_analyst_cannot_give_guidance():
    line = "I expect Q3 revenue of $500 million."
    assert _call(line, role="Analyst, Westlake Capital") == []


def test_outlook_that_runs_over_two_sentences():
    line = "For Q3 we expect higher costs. That gets us to earnings of $0.55 to $0.70 per share."
    assert [(g.period, g.metric, g.text) for g in _call(line)] == [
        ("2026Q3", "earnings per share", "$0.55 to $0.70")
    ]


def test_a_result_is_the_metrics_own_value():
    text = (
        "Laura Chen -- CFO\nRevenue grew 24% to $412 million. The storm took $14 million out of "
        "operating income. Capital spending drops to $590 million."
    )
    assert [(r.metric, r.text) for r in extract_results(text, Q2)] == [("revenue", "$412 million")]
