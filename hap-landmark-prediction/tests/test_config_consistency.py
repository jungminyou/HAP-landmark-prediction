"""config.py must be internally consistent, and BEST_CONFIG must match what CV chose.

The BEST_CONFIG vs selected_config.json check is skipped automatically on a synthetic
checkout (where results/ has been overwritten with meaningless numbers and
CANONICAL_VALUES.json is absent), so the suite stays green in both situations.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as CFG  # noqa: E402


def test_landmark_horizon_sums_to_window_end():
    # A landmark row at day t has a fully observed horizon iff t + HORIZON <= 30.
    assert CFG.LANDMARK_MAX_DAY + CFG.HORIZON_DAYS == 30


def test_three_outcomes():
    assert set(CFG.OUTCOMES) == {"aki", "shock", "composite"}


def test_three_fpca_components():
    # 3 components x 5 vital signs = 15 scores -> 45 trajectory features
    assert CFG.N_FPCA_COMPONENTS == 3


def test_test_fraction_is_a_fraction():
    assert 0.0 < CFG.TEST_FRACTION < 1.0


def test_best_config_keys_match_outcomes():
    assert set(CFG.BEST_CONFIG) == set(CFG.OUTCOMES)


def test_best_config_matches_cv_selection_on_real_checkout():
    canon = ROOT / "results" / "CANONICAL_VALUES.json"
    sel = ROOT / "results" / "selected_config.json"
    if not canon.exists() or not sel.exists():
        pytest.skip("synthetic or incomplete checkout: results/ not canonical")
    chosen = json.loads(sel.read_text())
    for outcome, v in chosen.items():
        assert CFG.BEST_CONFIG[outcome] == v["selected"], (
            f"{outcome}: config says {CFG.BEST_CONFIG[outcome]}, CV chose {v['selected']}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
