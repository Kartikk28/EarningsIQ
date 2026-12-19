import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from research.event_study import measure, portfolio  # noqa: E402
from research.text_features import NAMES, text_features  # noqa: E402

DAY = 80


def _prices(seed=0, n=120):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))


def test_past_features_ignore_everything_after_the_call():
    """Changing later prices must not change what was known before."""
    close, flat = _prices(), np.zeros(120)
    changed = close.copy()
    changed[DAY + 2 :] *= np.linspace(1, 3, 120 - DAY - 2)
    a, b = measure(close, flat, DAY), measure(changed, flat, DAY)
    assert (a.past_vol_20, a.past_vol_60, a.reaction) == (b.past_vol_20, b.past_vol_60, b.reaction)
    assert a.future_vol != b.future_vol and a.drift_5 != b.drift_5


def test_the_reaction_is_not_part_of_either_target():
    close, flat = _prices(), np.zeros(120)
    jumped = close.copy()
    jumped[DAY + 1 :] *= 1.2  # the stock jumps the morning after the call and stays there
    a, b = measure(close, flat, DAY), measure(jumped, flat, DAY)
    assert b.reaction == pytest.approx(a.reaction + math.log(1.2))
    assert b.drift_5 == pytest.approx(a.drift_5)
    assert b.future_vol == pytest.approx(a.future_vol)


def test_drift_is_measured_against_the_average_stock():
    market = np.full(120, 0.001)
    close = 100 * np.exp(np.cumsum(market))
    event = measure(close, market, DAY)
    assert event.drift_5 == pytest.approx(0) and event.drift_20 == pytest.approx(0)


def test_calls_without_enough_history_are_dropped():
    close = _prices()
    assert measure(close, np.zeros(120), 30) is None
    assert measure(close, np.zeros(120), 100) is None
    close[DAY - 5] = np.nan
    assert measure(close, np.zeros(120), DAY) is None


def test_portfolio_is_top_fifth_minus_bottom_fifth():
    y = np.arange(10.0)
    assert portfolio(y, y) == pytest.approx(8.5 - 0.5)


def test_text_features():
    values = dict(zip(NAMES, text_features("We may grow. Risk is strong 5%"), strict=True))
    assert values["hedge"] == pytest.approx(1000 / 6)
    assert values["uncertain"] == values["positive"] == pytest.approx(1000 / 6)
