"""
Remove exact-duplicate landmark rows from the source dataset.

The source landmark table contained 648 rows that were byte-identical duplicates
of another row (same PID, same landmark day, same values in all 96 columns),
affecting 360 patients.  They double-counted person-days in every risk set.
They are removed before any modelling.

    12,686 -> 12,038 landmark rows
    septic shock  4846 -> 4751 at-risk person-days
    AKI           9757 -> 9345
    composite     4361 -> 4315
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import config as CFG

def main() -> None:
    df = pd.read_csv(CFG.DATASET_PATH)
    n0 = len(df)
    dup = int(df.duplicated().sum())
    out = df.drop_duplicates().reset_index(drop=True)
    assert out.duplicated(["PID", "day_from_dx"]).sum() == 0, \
        "duplicate (PID, day) keys remain after exact de-duplication"
    dst = CFG.DERIVED_DATA_DIR / "landmark_dedup.csv"
    out.to_csv(dst, index=False)
    print(f"exact-duplicate rows removed : {dup}")
    print(f"landmark rows                : {n0} -> {len(out)}")
    print(f"wrote {dst}")
    print("\nSet HAP_DATASET to this file for all downstream scripts.")

if __name__ == "__main__":
    main()
