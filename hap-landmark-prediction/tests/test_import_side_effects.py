"""Importing a script must not train models or write result files.

This pins the fix for the `exec()`-based import that let a figure/export script silently re-run
the whole training pipeline and overwrite the canonical result tables. All shared definitions
now live in `model_core.py` (side-effect-free), and the executable scripts guard their work
behind `main()`. These tests fail if that regresses.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))


def _load(path_name, mod_name):
    spec = importlib.util.spec_from_file_location(mod_name, SRC / path_name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hash_tree(root: Path):
    """md5 of every file under root (name + bytes), so we can detect any write."""
    h = hashlib.md5()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def test_model_core_imports_without_side_effects():
    # model_core defines classes/functions only; importing it must not touch results/ or models/.
    repo = SRC.parent
    before = _hash_tree(repo / "results"), _hash_tree(repo / "models")
    _load("model_core.py", "model_core_test")
    after = _hash_tree(repo / "results"), _hash_tree(repo / "models")
    assert before == after, "importing model_core wrote to results/ or models/"


def test_model_core_exposes_expected_api():
    mc = _load("model_core.py", "model_core_api")
    for name in ["BinaryLogistic", "NumpyLSTM", "auc_roc", "auc_pr", "net_benefit",
                 "patient_split", "standardize", "trajectory_features", "vital_summary"]:
        assert hasattr(mc, name), f"model_core is missing {name}"


def test_no_script_uses_exec_of_source():
    # The exec(compile(read_text())) pattern is what coupled scripts to a re-run of 01. Ban it.
    offenders = []
    for p in SRC.glob("*.py"):
        text = p.read_text(encoding="utf-8")
        if "exec(compile(" in text:
            offenders.append(p.name)
    assert not offenders, f"scripts still exec source strings: {offenders}"


def test_training_script_has_main_guard():
    text = (SRC / "01_train_three_models.py").read_text(encoding="utf-8")
    assert 'if __name__ == "__main__"' in text, "01_train_three_models.py lacks a main() guard"
    # the training loop must be inside main(), not at module top level
    assert "def main(" in text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_all_xgboost_uses_single_thread():
    """Determinism guard: every XGBClassifier must set n_jobs=1. Multi-threaded histogram
    reductions are not bit-reproducible and shifted septic-shock AUROC 0.754 -> 0.769 between
    runs. This pins the fix so a stray n_jobs=4 cannot silently return."""
    offenders = []
    for p in SRC.glob("*.py"):
        text = p.read_text(encoding="utf-8")
        if "XGBClassifier" in text and "n_jobs=4" in text:
            offenders.append(p.name)
    assert not offenders, f"these still use multi-threaded XGBoost (n_jobs=4): {offenders}"


def test_config_pins_threads():
    """config must pin the BLAS/OpenMP thread pools to 1 (unless HAP_ALLOW_THREADS=1)."""
    text = (SRC / "config.py").read_text(encoding="utf-8")
    assert "OMP_NUM_THREADS" in text and "setdefault" in text, \
        "config.py no longer pins OMP_NUM_THREADS"


def test_run_mode_is_explicit():
    """config must derive run mode from HAP_RUN_MODE, not only from a path equality that
    breaks once HAP_DATASET is rewritten to a derived path."""
    text = (SRC / "config.py").read_text(encoding="utf-8")
    assert "HAP_RUN_MODE" in text, "config.py does not read HAP_RUN_MODE"


def test_each_outcome_loads_its_own_table():
    """The Table 2 bug fix: load_frames must take an outcome and resolve that outcome's own
    modelling table (the fPCA basis is outcome-specific)."""
    text = (SRC / "01_train_three_models.py").read_text(encoding="utf-8")
    assert "def load_frames(outcome)" in text, "load_frames must take an outcome argument"
    assert "_table_for(outcome)" in text, "load_frames must resolve the per-outcome table"


def test_average_precision_is_tie_order_invariant():
    """AP must not depend on the ordering of tied scores. The old hand-rolled auc_pr advanced
    the PR curve one row at a time, so y=[1,0], s=[0.5,0.5] gave 1.0 and permuting tied rows
    changed the value; average_precision_score is invariant and correct."""
    import numpy as np
    from itertools import permutations
    from sklearn.metrics import average_precision_score
    mc = _load("model_core.py", "model_core_ap")
    y = np.array([1, 0, 1, 0]); s = np.full(4, 0.5)
    ref = average_precision_score(y, s)
    vals = {round(mc.auc_pr(y[list(p)], s[list(p)]), 6) for p in permutations(range(4))}
    assert vals == {round(ref, 6)}, f"auc_pr is tie-order dependent: {vals}"


def test_project_ap_matches_sklearn_with_ties():
    """Across random arrays with rounded (tie-inducing) scores, auc_pr must equal sklearn."""
    import numpy as np
    from sklearn.metrics import average_precision_score
    mc = _load("model_core.py", "model_core_ap2")
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = rng.integers(10, 60)
        y = (rng.random(n) < 0.3).astype(int)
        if y.sum() == 0:
            y[rng.integers(0, n)] = 1
        s = np.round(rng.random(n), 1)  # rounding forces ties
        assert abs(mc.auc_pr(y, s) - average_precision_score(y, s)) < 1e-9


def test_no_handrolled_ap_remains():
    """No auc_pr should still compute AP by cumulative TP/FP over sorted rows."""
    import re
    offenders = []
    for p in SRC.glob("*.py"):
        t = p.read_text(encoding="utf-8")
        # isolate each auc_pr function body and check IT for the old cumulative-precision pattern
        for m in re.finditer(r"def auc_pr\(.*?\):(.*?)(?=\ndef |\Z)", t, re.S):
            body = m.group(1)
            if "average_precision_score" not in body and ("cumsum" in body):
                offenders.append(p.name)
    assert not offenders, f"hand-rolled AP still present in: {offenders}"
