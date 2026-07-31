# Tests

Fast, data-free regression tests for the invariants that matter most — the ones that would
silently corrupt results if they broke. They run on tiny in-memory inputs and need no patient
data.

```bash
pip install -r requirements.txt      # installs pytest
pytest -q                            # from the repository root
```

What is covered:

- **`test_labels.py`** — the landmark label is the *strictly future* window
  `(first_event_day > t) & (first_event_day <= t + horizon)`: an event on the landmark day
  itself is prevalent (label 0, and that row is not at risk), an event on `t+1..t+3` is a
  positive, and an event after the horizon is a negative.
- **`test_fpca.py`** — the fPCA curve at landmark day *t* is causal (uses only measurements on
  days `<= t`, holds flat afterwards) and the SVD sign convention is deterministic, so scores
  are reproducible across runs.
- **`test_vital_bounds.py`** — the physiological range filter in `00b_build_fpca.py` drops
  out-of-range vital-sign values (the behaviour the Methods section now describes).
- **`test_config_consistency.py`** — `config.py` constants are self-consistent
  (`LANDMARK_MAX_DAY + HORIZON_DAYS == 30`, three outcomes, three fPCA components) and
  `BEST_CONFIG` matches `results/selected_config.json` on a real-data checkout.

These complement `src/check_repo.py`, which checks the *released artefacts* (result tables,
model objects, fPCA diagnostics, decision-curve signs) rather than the *logic*.
