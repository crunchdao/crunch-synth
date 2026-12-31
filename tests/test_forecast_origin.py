from datetime import datetime, timezone
from unittest.mock import MagicMock

import numpy as np
import pytest

from crunch_synth.prices import PriceStore
from crunch_synth.tracker_evaluator import TrackerEvaluator

START_TS = 1_759_276_800  # 2025-10-01 00:00 UTC, minute-aligned
STEPS_1H = [60, 300, 900, 1800, 3600]


def _norm(scale):
    return {"type": "builtin", "name": "norm", "params": {"loc": 0.0, "scale": scale}}


def _evaluator(minutes=180, seed=0):
    rng = np.random.default_rng(seed)
    prices = 60_000 + np.cumsum(rng.normal(0, 10, minutes))
    store = PriceStore()
    store.add_prices("BTC", [(START_TS + 60 * i, float(p)) for i, p in enumerate(prices)])

    tracker = MagicMock()
    tracker.prices = store
    tracker.predict_all.side_effect = lambda asset, horizon, steps: {
        step: [_norm(10.0 * np.sqrt(step / 60)) for _ in range(horizon // step)] for step in steps
    }
    return TrackerEvaluator(tracker, score_volatility=False)


def _release_times(evaluator):
    return [entry[0] for entry in evaluator.quarantine_group.groups["BTC"].quarantine]


def test_default_origin_is_latest_price():
    evaluator = _evaluator()
    evaluator.enqueue_predictions("BTC", 3600, STEPS_1H)

    last_ts, _ = evaluator.tracker.prices.get_last_price("BTC")
    assert _release_times(evaluator) == [last_ts + 3600]


def test_explicit_origin_is_truncated_to_whole_seconds():
    evaluator = _evaluator()
    evaluator.enqueue_predictions("BTC", 3600, STEPS_1H, ts=START_TS + 60 * 10 + 43.87)

    assert _release_times(evaluator) == [START_TS + 60 * 10 + 43 + 3600]


def test_datetime_origin():
    evaluator = _evaluator()
    request = datetime.fromtimestamp(START_TS + 60 * 10 + 43.87, tz=timezone.utc)
    evaluator.enqueue_predictions("BTC", 3600, STEPS_1H, ts=request)

    assert _release_times(evaluator) == [START_TS + 60 * 10 + 43 + 3600]


def test_naive_datetime_origin_is_rejected():
    evaluator = _evaluator()
    with pytest.raises(ValueError, match="timezone-aware"):
        evaluator.enqueue_predictions("BTC", 3600, STEPS_1H, ts=datetime(2025, 10, 1, 0, 10, 43))


def test_origin_snaps_to_the_closest_minute():
    # A request 44s after the 00:10 bar is closest to the 00:11 bar: it must be scored
    # exactly like a forecast made on the 00:11 bar, not on the 00:10 one.
    late = _evaluator()
    late.enqueue_predictions("BTC", 3600, STEPS_1H, ts=START_TS + 60 * 10 + 44)
    on_next_bar = _evaluator()
    on_next_bar.enqueue_predictions("BTC", 3600, STEPS_1H, ts=START_TS + 60 * 11)
    on_latest_bar = _evaluator()
    on_latest_bar.enqueue_predictions("BTC", 3600, STEPS_1H, ts=START_TS + 60 * 10)

    def score(evaluator):
        entries = evaluator.quarantine_group.pop("BTC", START_TS + 60 * 179)
        return evaluator._score_quarantines("BTC", entries)

    late_score = score(late)
    assert late_score == pytest.approx(score(on_next_bar))
    assert late_score != pytest.approx(score(on_latest_bar))


def test_predict_passes_origin_through():
    evaluator = _evaluator()
    last_ts, _ = evaluator.tracker.prices.get_last_price("BTC")
    evaluator.predict("BTC", 3600, STEPS_1H, ts=last_ts + 43.87)

    assert _release_times(evaluator) == [last_ts + 43 + 3600]
