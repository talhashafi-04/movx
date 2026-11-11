"""Compare 2D and baseline-3D elbow angle and extension on every clip (Iteration 2).

For each clip this computes theta(t) from
  * 2d       : raw YOLO26x image keypoints (shoulder, elbow, wrist of the bowling arm)
  * 3d       : the lifted joints of one run in data/lift3d/<run>/
and the extension E = theta(BR) - min theta over [AH, BR], once with the labelled AH/BR and
once with the TCN-predicted AH/BR from outputs/tcn_eval.csv (held-out clips only), so that
event error is reported separately from angle error.

It also runs the TC-09 sanity check on the lift: the bowling-arm bone lengths should stay
nearly constant through the delivery (coefficient of variation over [AH-30, BR+30]).

There is no reference measurement yet, so 2D vs 3D is a comparison, not an accuracy claim.

    python src/eval_lift.py --run motionagformer_b-h36m_s1
writes outputs/lift3d/<run>/per_clip.csv, summary.csv and angle-curve plots.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from elbow_angle import COCO_R_ARM, H36M_R_ARM, angle_series, extension  # noqa: E402
from event_labels import DEFAULT_LABELS, get_events, natural_key, read_labels  # noqa: E402
from lift_3d import load_coco  # noqa: E402

GROUPS = [("train", lambda r: r["split"] == "train"), ("val", lambda r: r["split"] == "val"),
          ("test p6", lambda r: r["player"] == "p6"), ("test p10", lambda r: r["player"] == "p10")]


def tcn_events():
    p = ROOT / "outputs" / "tcn_eval.csv"
    if not p.exists():
        return {}
    with open(p, newline="") as f:
        return {r["clip"]: (int(r["pred_ah"]), int(r["pred_br"])) for r in csv.DictReader(f)}


def bone_cv(j3, ah, br):
    lo, hi = max(0, ah - 31), min(len(j3), br + 30)
    s, e, w = H36M_R_ARM
    out = []
    for a, b in ((s, e), (e, w)):
        L = np.linalg.norm(j3[lo:hi, a] - j3[lo:hi, b], axis=-1)
        out.append(float(L.std() / L.mean()))
    return out


def per_clip(run):
    labels, _ = read_labels(DEFAULT_LABELS)
    tcn = tcn_events()
    run_dir = ROOT / "data" / "lift3d" / run
    rows, curves = [], {}
    for clip in sorted(labels, key=natural_key):
        f = run_dir / (clip.replace("/", "_")[:-4] + ".npz")
        ev = get_events(labels, clip)
        if not f.exists() or ev is None:
            continue
        ah, br = ev
        th3 = angle_series(np.load(f)["kpts3d"], H36M_R_ARM)
        th2 = angle_series(load_coco(clip, ROOT / "data" / "yolo26x")[..., :2], COCO_R_ARM)
        r = {"clip": clip, "player": labels[clip]["player"], "split": labels[clip]["split"],
             "ah": ah, "br": br}
        for name, th in (("2d", th2), ("3d", th3)):
            e = extension(th, ah, br)
            r.update({f"{name}_ext": e["extension"], f"{name}_br": e["theta_br"],
                      f"{name}_min": e["theta_min"], f"{name}_tmin": e["t_min"]})
            if clip in tcn:
                pah, pbr = tcn[clip]
                r[f"{name}_ext_tcn"] = extension(th, pah, pbr)["extension"]
        r["upper_cv"], r["fore_cv"] = bone_cv(np.load(f)["kpts3d"], ah, br)
        rows.append(r)
        curves[clip] = (th2, th3, ah, br)
    return rows, curves


def summarise(rows):
    out = []
    for g, pick in GROUPS:
        sel = [r for r in rows if pick(r)]
        if not sel:
            continue
        a = lambda k: np.array([r[k] for r in sel if k in r], float)  # noqa: E731
        d = a("3d_ext") - a("2d_ext")
        s = {"group": g, "clips": len(sel),
             "ext_2d_mean": a("2d_ext").mean(), "ext_3d_mean": a("3d_ext").mean(),
             "ext_2d_sd": a("2d_ext").std(), "ext_3d_sd": a("3d_ext").std(),
             "diff_3d_minus_2d_mean": d.mean(), "diff_abs_mean": np.abs(d).mean(),
             "theta_br_2d_mean": a("2d_br").mean(), "theta_br_3d_mean": a("3d_br").mean(),
             "over15_2d": int((a("2d_ext") > 15).sum()), "over15_3d": int((a("3d_ext") > 15).sum()),
             "upper_cv_mean": a("upper_cv").mean(), "fore_cv_mean": a("fore_cv").mean()}
        for k in ("2d", "3d"):
            t = a(f"{k}_ext_tcn")
            if len(t):
                s[f"event_err_{k}_abs_mean"] = np.abs(t - a(f"{k}_ext")).mean()
        out.append(s)
    return out


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})


def plot(curves, rows, out_dir, pad=30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 9})
    by_player = defaultdict(list)
    for r in rows:
        by_player[r["player"]].append(r["clip"])
    for player, clips in sorted(by_player.items(), key=lambda kv: natural_key(kv[0])):
        n = len(clips)
        fig, axes = plt.subplots(n, 1, figsize=(6.5, 1.9 * n), squeeze=False)
        for ax, clip in zip(axes[:, 0], clips):
            th2, th3, ah, br = curves[clip]
            lo, hi = max(1, ah - pad), min(len(th2), br + pad)
            t = np.arange(lo, hi + 1)
            ax.axvspan(ah, br, color="0.92", lw=0)
            ax.plot(t, th2[lo - 1:hi], color="0.45", lw=1.2, ls="--", label="2D image angle")
            ax.plot(t, th3[lo - 1:hi], color="#8c2d04", lw=1.4, label="3D lifted angle")
            for th, c in ((th2, "0.45"), (th3, "#8c2d04")):
                e = extension(th, ah, br)
                ax.plot([e["t_min"], br], [e["theta_min"], e["theta_br"]], "o", color=c, ms=3)
            e2, e3 = extension(th2, ah, br)["extension"], extension(th3, ah, br)["extension"]
            ax.set_title(f"{clip}   E(2D) = {e2:.1f}°   E(3D) = {e3:.1f}°", fontsize=8.5, loc="left")
            ax.set_ylabel("elbow angle (°)")
            ax.text(ah, ax.get_ylim()[0], " AH", va="bottom", fontsize=7)
            ax.text(br, ax.get_ylim()[0], " BR", va="bottom", fontsize=7)
        axes[-1, 0].set_xlabel("frame (240 fps)")
        axes[0, 0].legend(loc="lower left", fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"angle_curves_{player}.png", dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="motionagformer_b-h36m_s1")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    out_dir = ROOT / "outputs" / "lift3d" / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, curves = per_clip(a.run)
    summ = summarise(rows)
    write_csv(out_dir / "per_clip.csv", rows)
    write_csv(out_dir / "summary.csv", summ)
    for s in summ:
        print(f"{s['group']:9s} n={s['clips']:2d}  E2D {s['ext_2d_mean']:5.1f}±{s['ext_2d_sd']:4.1f}  "
              f"E3D {s['ext_3d_mean']:5.1f}±{s['ext_3d_sd']:4.1f}  |3D-2D| {s['diff_abs_mean']:4.1f}  "
              f">15: {s['over15_2d']}/{s['over15_3d']}  boneCV {s['upper_cv_mean']:.3f}/{s['fore_cv_mean']:.3f}  "
              + "  ".join(f"{k}={v:.2f}" for k, v in s.items() if k.startswith("event_err")))
    if not a.no_plots:
        plot(curves, rows, out_dir)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
