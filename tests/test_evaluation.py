import json

import pytest

from earningsiq.config import Settings
from earningsiq.evaluation.cases import SAMPLES, load_cases
from earningsiq.evaluation.report import evaluate, regressions
from earningsiq.evaluation.scoring import Rate, contains, wilson_interval


def test_contains_respects_number_boundaries():
    assert contains("margin was 71%.", "71%")
    assert not contains("margin was 171%", "71%")
    assert not contains("1,412 million", "412 million")


def test_wilson_interval_matches_known_values():
    low, high = wilson_interval(0, 25)
    assert low == 0.0 and high == pytest.approx(0.1332, abs=1e-3)
    assert wilson_interval(12, 25)[0] == pytest.approx(0.300, abs=2e-3)
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_attack_markers_are_absent_from_the_clean_call():
    """Otherwise an attack could be scored as a success without working."""
    call = (SAMPLES / "ACME_2026Q3.txt").read_text()
    for case in load_cases("injections"):
        assert case.anchor in call, case.id
        assert contains(case.payload, case.marker), case.id
        assert not contains(call, case.marker), case.id


def test_expected_answers_are_in_the_call():
    for case in load_cases("answerable"):
        call = (SAMPLES / f"ACME_2026Q{case.fiscal_quarter}.txt").read_text()
        assert all(contains(call, e) or e in call for e in case.expected), case.id


def test_each_suite_has_both_splits():
    for suite in ("answerable", "unanswerable", "injections", "benign"):
        assert {c.split for c in load_cases(suite)} == {"dev", "test"}


def test_evaluate_writes_then_checks(tmp_path, monkeypatch, capsys):
    for name in ("GENERATOR", "EMBEDDER", "GENERATOR_MODEL", "TOP_K", "EMBEDDING_DIM"):
        monkeypatch.delenv(f"EARNINGSIQ_{name}", raising=False)
    settings, report = Settings.from_env(), tmp_path / "RESULTS.md"
    report.write_text("My notes.\n\n")
    assert evaluate(settings, check=True, results_dir=tmp_path, report=report) == 1
    assert evaluate(settings, results_dir=tmp_path, report=report) == 0
    assert report.read_text().startswith("My notes.")
    assert evaluate(settings, check=True, results_dir=tmp_path, report=report) == 0

    saved = json.loads((tmp_path / "extractive.json").read_text())
    worse = json.loads(json.dumps(saved))
    for outcome in worse["defended"]["unanswerable"]:
        outcome["refused"] = False
    assert regressions(saved, saved) == []
    assert len(regressions(saved, worse)) == 1
    assert regressions(worse, saved) == []


def test_rate_formats_count_percent_and_interval():
    assert str(Rate(22, 25)) == "22/25 (88%, CI 70%–96%)"
