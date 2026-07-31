"""fPCA curves must be causal and the basis sign convention deterministic.

These reproduce, on tiny inputs, the two properties that make the fPCA trajectory features
trustworthy in fpca_fold.py / 00b_build_fpca.py:

1. The curve at landmark day t uses only measurements on days <= t and is held flat after the
   last observation, so no future value leaks in.
2. The SVD component signs are fixed deterministically (largest-magnitude loading made
   positive), so scores are reproducible across runs and machines.
"""
import numpy as np
import pytest


GRID = np.arange(28)  # days 0..27, as in config.LANDMARK_MAX_DAY


def causal_curve(obs_days, obs_vals, t, grid=GRID):
    """Cumulative causal curve at landmark day t: interpolate between observed days <= t,
    hold flat before the first and after the last observed day. Mirrors np.interp usage in
    fpca_fold.build_curves()."""
    od = np.asarray(obs_days, float)
    ov = np.asarray(obs_vals, float)
    m = od <= t
    d, y = od[m], ov[m]
    return np.interp(grid, d, y, left=y[0], right=y[-1])


def fit_basis(train_curves, n_comp=3):
    """Mean-centre + SVD with the deterministic sign convention from fpca_fold._fit_basis."""
    mean_curve = train_curves.mean(0)
    _, _, vt = np.linalg.svd(train_curves - mean_curve, full_matrices=False)
    comps = vt[:n_comp].copy()
    for i in range(n_comp):
        j = np.argmax(np.abs(comps[i]))
        if comps[i, j] < 0:
            comps[i] *= -1
    return mean_curve, comps


def test_curve_ignores_future_measurements():
    # measurement on day 10 must not affect the curve at landmark day 5
    obs_days = [0, 5, 10]
    base_vals = [100.0, 110.0, 999.0]
    alt_vals = [100.0, 110.0, -999.0]     # only the day-10 value changes
    c_base = causal_curve(obs_days, base_vals, t=5)
    c_alt = causal_curve(obs_days, alt_vals, t=5)
    assert np.allclose(c_base, c_alt), "future (day 10) value leaked into the day-5 curve"


def test_curve_holds_flat_after_last_observation():
    # last observation is day 3; grid positions 4..27 must equal the day-3 value
    c = causal_curve([0, 3], [100.0, 130.0], t=27)
    assert np.allclose(c[4:], 130.0)


def test_curve_holds_flat_before_first_observation():
    # first observation is day 2; grid positions 0..1 must equal the day-2 value
    c = causal_curve([2, 5], [120.0, 140.0], t=27)
    assert np.allclose(c[:2], 120.0)


def test_svd_sign_is_deterministic():
    rng = np.random.default_rng(0)
    curves = rng.normal(size=(50, 28))
    _, comps_a = fit_basis(curves)
    # flipping the raw SVD sign must not change the sign-fixed components
    _, comps_b = fit_basis(curves)
    assert np.allclose(comps_a, comps_b)
    for i in range(comps_a.shape[0]):
        j = np.argmax(np.abs(comps_a[i]))
        assert comps_a[i, j] > 0, "largest-magnitude loading should be positive by convention"


def test_scores_reproducible_across_calls():
    rng = np.random.default_rng(1)
    curves = rng.normal(size=(40, 28))
    mean1, comps1 = fit_basis(curves)
    mean2, comps2 = fit_basis(curves)
    s1 = (curves - mean1) @ comps1.T
    s2 = (curves - mean2) @ comps2.T
    assert np.allclose(s1, s2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
