"""One table comparing lifter runs on our 84 clips (output of src/eval_lift.py for each run).

    python src/compare_lifters.py motionagformer_b-h36m_s1 motionagformer_ft-main_s1 ...

For each run and group (train, val, test p6, test p10) it reports the median extension, the median
|3D - 2D| gap, the median bone-length variation of the upper arm and forearm (a rigid arm is 0),
and the number of clips over 15 deg. Writes outputs/lift3d/comparison.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [("train", lambda r: r["split"] == "train"), ("val", lambda r: r["split"] == "val"),
          ("test p6", lambda r: r["player"] == "p6"), ("test p10", lambda r: r["player"] == "p10")]


def main(runs):
    rows = []
    for run in runs:
        f = ROOT / "outputs" / "lift3d" / run / "per_clip.csv"
        if not f.exists():
            print("missing", f)
            continue
        data = list(csv.DictReader(open(f)))
        for g, pick in GROUPS:
            s = [r for r in data if pick(r)]
            a = lambda k: np.array([float(r[k]) for r in s])  # noqa: E731
            rows.append({"run": run, "group": g, "clips": len(s),
                         "median_E_2d": round(float(np.median(a("2d_ext"))), 1),
                         "median_E_3d": round(float(np.median(a("3d_ext"))), 1),
                         "median_gap_3d_2d": round(float(np.median(abs(a("3d_ext") - a("2d_ext")))), 1),
                         "bone_var_upper_pct": round(100 * float(np.median(a("upper_cv"))), 1),
                         "bone_var_fore_pct": round(100 * float(np.median(a("fore_cv"))), 1),
                         "clips_over_15": int((a("3d_ext") > 15).sum())})
    out = ROOT / "outputs" / "lift3d" / "comparison.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'run':32s} {'group':9s} {'E2D':>5s} {'E3D':>5s} {'gap':>5s} {'bone up%':>8s} {'bone fo%':>8s} {'>15':>4s}")
    for r in rows:
        print(f"{r['run']:32s} {r['group']:9s} {r['median_E_2d']:5.1f} {r['median_E_3d']:5.1f} "
              f"{r['median_gap_3d_2d']:5.1f} {r['bone_var_upper_pct']:8.1f} {r['bone_var_fore_pct']:8.1f} "
              f"{r['clips_over_15']:4d}")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
