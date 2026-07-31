"""The landmark label must be the strictly-future window.

For a landmark day t and horizon h, a row is positive iff the first event day falls in
t+1 .. t+h. An event on day t itself is prevalent (not a future outcome); an event after
t+h is a negative. This mirrors the label construction in 01_train_three_models.py:

    y = (first_event_day > t) & (first_event_day <= t + HORIZON_DAYS)

If this ever regresses (e.g. `>=` instead of `>`), prevalent events leak into the positive
class and discrimination is silently inflated, so it is worth pinning directly.
"""
import numpy as np
import pandas as pd
import pytest


HORIZON = 3


def label(day_from_dx: np.ndarray, first_event_day: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    t = np.asarray(day_from_dx, float)
    e = np.asarray(first_event_day, float)
    return ((e > t) & (e <= t + horizon)).astype(int)


def test_event_within_horizon_is_positive():
    # event on t+1, t+2, t+3 -> positive at landmark t
    for delta in (1, 2, 3):
        assert label([5], [5 + delta])[0] == 1, f"event at t+{delta} should be positive"


def test_event_on_landmark_day_is_not_positive():
    # prevalent event (on day t) is never a future outcome for that landmark
    assert label([5], [5])[0] == 0


def test_event_after_horizon_is_negative():
    # event on t+4 is outside the 3-day horizon
    assert label([5], [9])[0] == 0


def test_no_event_is_negative():
    assert label([5], [np.nan])[0] == 0


def test_vectorised_matches_scalar():
    days = np.array([0, 1, 2, 3, 10, 27])
    events = np.array([3, 3, 5, 3, np.nan, 30])
    got = label(days, events)
    want = np.array([(e > t) and (e <= t + HORIZON) for t, e in zip(days, events)], int)
    assert np.array_equal(got, want)


def test_boundary_exactness():
    # exactly at the horizon edge: t+3 positive, t+4 negative, t itself negative
    assert label([0], [3])[0] == 1
    assert label([0], [4])[0] == 0
    assert label([0], [0])[0] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
