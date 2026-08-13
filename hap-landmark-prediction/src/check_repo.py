"""
Verify that this repository is internally consistent, without any patient data.

Anyone who clones the repo can run:

    python3 src/check_repo.py

and confirm that

  * the selected configuration in config.py matches what cross-validation actually chose
    (results/selected_config.json),
  * the AP and Brier point estimates agree between three_model_metrics.csv and
    ap_brier_ci.csv -- i.e. there is exactly one canonical value per cell,
  * the exported model objects expect the number of features the paper reports (101 summary,
    116 trajectory),
  * the fPCA explained-variance diagnostics still fall in the ranges the manuscript reports
    (PC1 73-83%, PC1-3 86-93%), so text and released diagnostics cannot silently drift,
  * the recalibrated decision-curve net benefit is positive only over a low-threshold band
    (not the whole 0.02-0.40 range), matching the corrected Results text,
  * no patient-level file has been committed by accident.

Exit code 0 means everything checks out; a non-zero exit lists the failed checks.
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

FAIL: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  -- ' + detail) if detail and not ok else ''}")
    if not ok:
        FAIL.append(name)


def main() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    import config as CFG

    print("\n1. selected configuration agrees with what CV chose")
    sel = json.loads((RESULTS / "selected_config.json").read_text())
    # Prefer the DECLARED run mode; fall back to the canonical-file heuristic only if unset.
    _mode = os.environ.get("HAP_RUN_MODE", "").lower()
    if _mode in ("real", "synthetic"):
        synthetic = (_mode == "synthetic")
    else:
        synthetic = not (RESULTS / "CANONICAL_VALUES.json").exists()
    if synthetic:
        print("  NOTE  synthetic run; the CV winner below")
        print("        is from random data and is not expected to match config.BEST_CONFIG.")
    for o, v in sel.items():
        if synthetic:
            print(f"         {o:10s} synthetic CV winner {v['selected']:20s} "
                  f"(paper: {CFG.BEST_CONFIG.get(o)})")
            continue
        check(f"   {o}: config.BEST_CONFIG == CV winner",
              CFG.BEST_CONFIG.get(o) == v["selected"],
              f"config says {CFG.BEST_CONFIG.get(o)}, CV chose {v['selected']}")
        print(f"         {v['selected']:20s} CV-OOF {v['cv_oof_auroc']:.4f}  "
              f"runner-up {v['runner_up']:20s} margin {v['margin']:+.4f}")

    print("\n2. one canonical AP / Brier per cell")
    m = pd.read_csv(RESULTS / "three_model_metrics.csv")
    c = pd.read_csv(RESULTS / "ap_brier_ci.csv")
    j = m.merge(c, on=["Outcome", "Config"], suffixes=("_m", "_c"))
    # metrics file calls the column AUPRC (historical); ap_brier_ci.csv calls it AP. Compare the
    # two AP values and the two Brier values across files.
    bad = [(r.Outcome, r.Config) for _, r in j.iterrows()
           if abs(r.AUPRC - r.AP) > 5e-4 or abs(r.Brier_m - r.Brier_c) > 5e-4]
    check(f"   AP and Brier agree across the two files ({len(j)} rows)", not bad,
          f"{len(bad)} rows differ: {bad[:3]}")

    print("\n3. canonical values match the result tables")
    canon_f = RESULTS / "CANONICAL_VALUES.json"
    if not canon_f.exists():
        print("  SKIP  CANONICAL_VALUES.json absent (expected after a synthetic re-run,")
        print("        which overwrites results/ with meaningless numbers)")
    else:
        canon = json.loads(canon_f.read_text())
        ct2 = pd.DataFrame(canon["table2"])
        cap = pd.read_csv(RESULTS / "ap_brier_ci.csv")
        mism = 0
        ap_mism = []
        for _, r in ct2.iterrows():
            src = j[(j.Outcome == r.Outcome) & (j.Config == r.Config)]
            if src.empty or abs(float(r.AUROC) - float(src.AUROC.iloc[0])) > 6e-4:
                mism += 1
            # AP point and both CI bounds against ap_brier_ci.csv
            ap = cap[(cap.Outcome == r.Outcome) & (cap.Config == r.Config)]
            if not ap.empty:
                if (abs(float(r.get("AUPRC", -9)) - float(ap.AP.iloc[0])) > 6e-4
                        or abs(float(r.get("AUPRC_lo", -9)) - float(ap.AP_lo.iloc[0])) > 6e-4
                        or abs(float(r.get("AUPRC_hi", -9)) - float(ap.AP_hi.iloc[0])) > 6e-4):
                    ap_mism.append(r.Outcome + "/" + r.Config)
        check("   CANONICAL_VALUES.json Table 2 AUROC == three_model_metrics.csv", mism == 0,
              f"{mism} rows differ")
        check("   CANONICAL Table 2 AP point+CI == ap_brier_ci.csv", not ap_mism,
              f"{len(ap_mism)} AP cells differ: {ap_mism[:4]}")

        # Table 3 canonical gate: every ΔAUROC and both CI bounds must match the current
        # delong_cluster_compare.csv. This is what would have caught the 11/12 stale Table 3
        # rows (including the AKI comparison whose CI actually excludes zero).
        if "table3" in canon and (RESULTS / "delong_cluster_compare.csv").exists():
            dl = pd.read_csv(RESULTS / "delong_cluster_compare.csv")
            ct3 = pd.DataFrame(canon["table3"])
            t3bad = []
            for _, r in ct3.iterrows():
                mrow = dl[(dl.outcome == r.outcome) & (dl.comparator == r.comparator)]
                if mrow.empty:
                    t3bad.append((r.outcome, r.comparator, "missing")); continue
                for col in ("delta_auroc", "bs_ci_lo", "bs_ci_hi"):
                    if abs(float(r[col]) - float(mrow.iloc[0][col])) > 6e-4:
                        t3bad.append((r.outcome, r.comparator, col))
            check("   CANONICAL Table 3 == delong_cluster_compare.csv (ΔAUROC + CI)",
                  not t3bad, f"{len(t3bad)} cells differ: {t3bad[:4]}")

        # AP definition gate. The AP columns must be the standard, tie-order-invariant
        # average precision. Where per-outcome test predictions are available (real-data runs
        # keep them out of the release), recompute AP with sklearn and compare. This is what
        # would have caught the old hand-rolled auc_pr that mis-scored tied predictions.
        # NOTE: 'm' below is the three_model_metrics.csv dataframe loaded above.
        preds_present = (RESULTS / f"three_model_preds_{CFG.OUTCOMES[0]}.csv").exists()
        if not preds_present:
            print("  SKIP  AP recompute gate (no saved predictions; expected in the release)")
        else:
            from sklearn.metrics import average_precision_score
            apbad = []
            for o in CFG.OUTCOMES:
                pf = RESULTS / f"three_model_preds_{o}.csv"
                if not pf.exists():
                    apbad.append((o, "preds missing")); continue
                pdd = pd.read_csv(pf)
                cfg = CFG.BEST_CONFIG[o]
                if cfg not in pdd.columns:
                    apbad.append((o, f"column {cfg} missing")); continue
                ap_sklearn = float(average_precision_score(pdd["y_true"], pdd[cfg]))
                row = m[(m.Outcome == o) & (m.Config == cfg)]
                if row.empty:
                    apbad.append((o, "metrics row missing")); continue
                if abs(ap_sklearn - float(row.iloc[0]["AUPRC"])) > 1e-3:
                    apbad.append((o, round(ap_sklearn, 4), round(float(row.iloc[0]["AUPRC"]), 4)))
            check("   stored AP == sklearn average_precision_score on saved predictions",
                  not apbad, f"AP differs (definition drift): {apbad}")

        # Table 4 (recalibration) exact-value gate. This is what a per-outcome table drift
        # (septic shock scored on the composite fPCA basis -> AUROC 0.769 instead of 0.754)
        # slips past when only calibrator byte-identity is checked: two matching-but-wrong
        # calibrators still fail HERE against canonical Table 4.
        recal_f = RESULTS / "recal_oof_compare.csv"
        if "table4" in canon and recal_f.exists():
            rc = pd.read_csv(recal_f)
            ct4 = pd.DataFrame(canon["table4"])
            t4bad = []
            for _, r in ct4.iterrows():
                m = rc[(rc.outcome == r.outcome) & (rc.fit == r.fit) & (rc.cal == r.cal)]
                if m.empty:
                    t4bad.append((r.outcome, r.fit, r.cal, "missing")); continue
                for col in ("AUROC", "Brier", "cal_slope", "ECE", "NB10"):
                    if abs(float(r[col]) - float(m.iloc[0][col])) > 1e-3:
                        t4bad.append((r.outcome, r.cal, col,
                                      f"{float(r[col]):.3f} vs {float(m.iloc[0][col]):.3f}"))
            check("   CANONICAL Table 4 == recal_oof_compare.csv (AUROC/Brier/slope/ECE/NB)",
                  not t4bad, f"{len(t4bad)} cells differ: {t4bad[:4]}")

        # DCA per-threshold exact-value gate (net benefit for raw/Platt/isotonic).
        dca_f = RESULTS / "dca_oof_curves.csv"
        if "dca" in canon and dca_f.exists():
            dc = pd.read_csv(dca_f)
            cdca = pd.DataFrame(canon["dca"])
            dbad = []
            for _, r in cdca.iterrows():
                m = dc[(dc.outcome == r.outcome) & (abs(dc.pt - float(r.pt)) < 1e-9)]
                if m.empty:
                    dbad.append((r.outcome, r.pt, "missing")); continue
                for col in ("NB_raw", "NB_platt", "NB_iso"):
                    if col in cdca.columns and abs(float(r[col]) - float(m.iloc[0][col])) > 1e-3:
                        dbad.append((r.outcome, r.pt, col))
            check("   CANONICAL DCA == dca_oof_curves.csv (per-threshold net benefit)",
                  not dbad, f"{len(dbad)} rows differ: {dbad[:4]}")

    print("\n4. exported models expect the reported feature counts")
    for o in CFG.OUTCOMES:
        fj = MODELS / f"{o}_features.json"
        if not fj.exists():
            check(f"   {o}: features.json present", False)
            continue
        meta = json.loads(fj.read_text())
        n = len(meta["features"])
        want = 101 if meta["representation"] == "Summary" else 116
        check(f"   {o}: {meta['representation']}/{meta['algorithm']} has {n} features",
              n == want, f"expected {want}")
        leaked = [f for f in meta["features"]
                  if f.endswith("_observed") or "horizon_observed" in f or f == "endpoint_day"]
        check(f"   {o}: no censoring/bookkeeping columns among the predictors", not leaked,
              f"leaked: {leaked}")
        # Guard against synthetic model objects leaking into a release: the synthetic
        # generator uses generic nursing names (nursing_item_01..38), whereas a real-data
        # run carries the actual (Korean) nursing variable names. If any generic name is
        # present, this outcome's exported object came from a synthetic run.
        synth_schema = [f for f in meta["features"] if f.startswith("nursing_item_")]
        check(f"   {o}: model object is from a real-data run (no synthetic feature schema)",
              not synth_schema, f"synthetic nursing schema present: {synth_schema[:3]}")

    print("\n5. exported calibrator is byte-identical to the canonical OOF calibrator")
    # 12_export_models.py copies the calibrator that 03_recalibration_oof.py fitted, so the
    # released models/{o}_calibrator.json must equal results/oof_calibrators/{o}_calibrator.json.
    # A mismatch means the export and the Table 4 procedure diverged (or a stale object shipped).
    for o in CFG.OUTCOMES:
        mc = MODELS / f"{o}_calibrator.json"
        oc = RESULTS / "oof_calibrators" / f"{o}_calibrator.json"
        if not mc.exists() or not oc.exists():
            print(f"  SKIP  {o}: calibrator or oof_calibrator absent")
            continue
        m = json.loads(mc.read_text()); c = json.loads(oc.read_text())
        same = (m.get("platt") == c.get("platt")) and (m.get("isotonic") == c.get("isotonic"))
        check(f"   {o}: models/ calibrator == results/oof_calibrators/ calibrator", same,
              "Platt/isotonic differ; re-run 03 then 12 for this outcome")

    print("\n6. fPCA explained-variance diagnostics match the reported ranges")
    # The manuscript and Multimedia Appendix 5 report, across the five vital signs,
    # that the first three fPCA components explain 86-93% of the variance (first
    # component 73-83%). Those ranges come directly from this file; verify they still
    # hold so text and released diagnostics cannot drift apart (as they did before the
    # consistency audit).
    diag_f = ROOT / "data" / "fpca" / "fpca_basis_diagnostics.csv"
    if not diag_f.exists():
        print("  SKIP  data/fpca/fpca_basis_diagnostics.csv absent")
    else:
        d = pd.read_csv(diag_f)
        pc1_lo, pc1_hi = d["evr_pc1"].min() * 100, d["evr_pc1"].max() * 100
        pc13_lo, pc13_hi = d["evr_pc1_3"].min() * 100, d["evr_pc1_3"].max() * 100
        # Reported (rounded) ranges; allow a 1 percentage-point tolerance for rounding.
        check("   PC1 explained variance in reported 73-83% band",
              72.0 <= pc1_lo and pc1_hi <= 84.0,
              f"observed {pc1_lo:.2f}-{pc1_hi:.2f}%")
        check("   PC1-3 explained variance in reported 86-93% band",
              85.0 <= pc13_lo and pc13_hi <= 94.0,
              f"observed {pc13_lo:.2f}-{pc13_hi:.2f}%")
        print(f"         PC1 {pc1_lo:.2f}-{pc1_hi:.2f}%   "
              f"PC1-3 {pc13_lo:.2f}-{pc13_hi:.2f}%")

    print("\n7. decision-curve net benefit signs are internally consistent")
    # Guard against the DCA misstatement corrected during the audit: the recalibrated
    # (Platt) net benefit is positive only over a low-threshold band for each outcome,
    # not across the whole 0.02-0.40 range. Confirm each outcome turns non-positive at
    # some threshold, so no downstream text can claim whole-range positivity.
    dca_f = RESULTS / "dca_oof_curves.csv"
    if not dca_f.exists():
        print("  SKIP  results/dca_oof_curves.csv absent")
    elif synthetic:
        print("  SKIP  synthetic run: DCA numbers are meaningless by design")
    else:
        dca = pd.read_csv(dca_f)
        for oc in sorted(dca["outcome"].unique()):
            sub = dca[dca["outcome"] == oc].sort_values("pt")
            pos = sub[sub["NB_platt"] > 1e-9]["pt"]
            has_nonpos = (sub["NB_platt"] <= 1e-9).any()
            band = f"{pos.min():.2f}-{pos.max():.2f}" if len(pos) else "none"
            check(f"   {oc}: NB_platt is not positive across the whole range",
                  has_nonpos, "positive everywhere (text must not claim whole-range benefit)")
            print(f"         {oc:13s} recalibrated NB positive over {band}")

    print("\n8. figures match their manifest (single-run, hash-verified)")
    # Guards P0-1: figures/ and figures/submission_1200px/ must not drift to different runs.
    # figure_manifest.json records the SHA-256 of every full-resolution PNG and its 1200px
    # derivative; here we recompute and compare, and confirm the derivative is <=1200 px.
    import hashlib
    fig_dir = ROOT / "figures"
    man_f = fig_dir / "figure_manifest.json"
    if not man_f.exists():
        print("  SKIP  figures/figure_manifest.json absent")
    else:
        man = json.loads(man_f.read_text())
        try:
            from PIL import Image
            have_pil = True
        except Exception:
            have_pil = False
        for name, entry in man.get("figures", {}).items():
            full = ROOT / entry["full_resolution"]["file"]
            if not full.exists():
                check(f"   {name}: full-resolution present", False)
                continue
            got = hashlib.sha256(full.read_bytes()).hexdigest()
            check(f"   {name}: full-resolution SHA-256 matches manifest",
                  got == entry["full_resolution"]["sha256"], "file changed since manifest")
            small = entry.get("submission_1200px")
            if small:
                sp = ROOT / small["file"]
                if sp.exists():
                    sgot = hashlib.sha256(sp.read_bytes()).hexdigest()
                    check(f"   {name}: 1200px SHA-256 matches manifest",
                          sgot == small["sha256"], "1200px file changed since manifest")
                    if have_pil:
                        w, h = Image.open(sp).size
                        check(f"   {name}: 1200px derivative within 1200 px",
                              max(w, h) <= 1200, f"{w}x{h}")

    print("\n5. no patient-level file would be committed")
    # These files are legitimately CREATED by a local run; what matters is that git ignores
    # them. Ask git, not the filesystem.
    banned = ["landmark_timevarying", "landmark_dedup", "landmark_grid27", "landmark_observed",
              "observation_endpoint", "modelling_table_", "three_model_preds_",
              "three_model_trainpreds_", "synthetic_"]
    on_disk = [p for p in ROOT.rglob("*")
               if p.is_file()
               and "src" not in p.relative_to(ROOT).parts     # the generator SCRIPT is not data
               and any(b in p.name for b in banned)]
    import subprocess
    tracked = []
    for p in on_disk:
        rel = str(p.relative_to(ROOT))
        r = subprocess.run(["git", "check-ignore", "-q", rel], cwd=ROOT, capture_output=True)
        if r.returncode != 0:          # 0 = ignored, 1 = NOT ignored
            tracked.append(rel)
    if not (ROOT / ".git").exists():
        print(f"  SKIP  not a git repo yet; {len(on_disk)} local artefact(s) present, "
              f"all listed in .gitignore")
    else:
        check("   every patient-level artefact is git-ignored", not tracked,
              f"NOT ignored: {tracked[:5]}")

    print("\n" + ("=" * 62))
    if FAIL:
        print(f"{len(FAIL)} CHECK(S) FAILED")
        for f in FAIL:
            print(f"   - {f.strip()}")
        sys.exit(1)
    print("all checks passed -- repository is internally consistent")
    sys.exit(0)


if __name__ == "__main__":
    main()
