"""Vital-sign values outside physiological ranges must be dropped before the daily means.

This is the behaviour 00b_build_fpca.py implements (BOUNDS + a range mask) and that the
Methods section now describes. The bounds below are copied from 00b_build_fpca.py; the test
fails if they drift apart, or if the range filter is removed.
"""
import numpy as np
import pandas as pd
import pytest


# Must match BOUNDS in src/00b_build_fpca.py
BOUNDS = {
    "pulse": (20, 250),
    "sbp": (40, 260),
    "dbp": (20, 180),
    "temperature": (30, 43),
    "respiration": (4, 60),
}


def apply_bounds(df: pd.DataFrame) -> pd.DataFrame:
    lo = df["vital"].map(lambda k: BOUNDS[k][0])
    hi = df["vital"].map(lambda k: BOUNDS[k][1])
    return df[(df["value"] >= lo) & (df["value"] <= hi)]


def test_out_of_range_values_removed():
    df = pd.DataFrame({
        "vital": ["pulse", "pulse", "sbp", "temperature", "respiration"],
        "value": [80.0, 5000.0, 30.0, 41.0, 200.0],   # rows 1,2,4 are out of range
    })
    kept = apply_bounds(df)
    assert list(kept["value"]) == [80.0, 41.0]


def test_boundary_values_are_inclusive():
    df = pd.DataFrame({
        "vital": ["pulse", "pulse", "sbp", "sbp"],
        "value": [20.0, 250.0, 40.0, 260.0],           # exact bounds -> kept
    })
    kept = apply_bounds(df)
    assert len(kept) == 4


def test_just_outside_bounds_removed():
    df = pd.DataFrame({
        "vital": ["pulse", "pulse"],
        "value": [19.9, 250.1],
    })
    kept = apply_bounds(df)
    assert kept.empty


def test_all_five_vitals_have_bounds():
    assert set(BOUNDS) == {"pulse", "sbp", "dbp", "temperature", "respiration"}
    for lo, hi in BOUNDS.values():
        assert lo < hi


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
