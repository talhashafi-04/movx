#!/usr/bin/env python3
"""Render one raw clip going through the whole movx two-pass pipeline, as a single video.

    1. title card
    2. pass 1: the whole raw clip with the YOLO26n skeleton on every frame
    3. pass-1 TCN: AH/BR probabilities over the clip, the rough AH/BR and the AH-60..BR+60 window
    4. pass 2: the window again, slower, with the YOLO26x skeleton and a zoomed inset of the bowler
    5. pass-2 TCN: AH/BR probabilities over the window, then the final AH and BR frames side by side
       with the elbow angles and the extension, against the human-labelled arm points (white rings)

It reuses the keypoints cached by eval_pass1.py (pass 1) and eval_two_pass.py (pass 2), and runs
the TCN with the dev server's own code, so the numbers are the app's.

    python src/render_pipeline_video.py --raw-dir outputs/raw_valtest --clip 20261008_140301 \\
        --pass2-cache outputs/two_pass_eval_tflite/pose_yolo26x-pose-movx-v2_w8a32 \\
        --tcn outputs/export_v2/tcn.bin
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_two_pass as E  # noqa: E402

P = E.P
W, H = 1280, 720               # video panel
CH = 280                       # chart panel height
S = W / 1920
FPS = 30
NANO, BIG = (0, 200, 255), (255, 170, 0)          # skeleton colours (BGR)
AH_C, BR_C = (0, 140, 255), (255, 255, 0)          # AH orange, BR cyan
GREY = (90, 90, 90)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--clip", required=True, help="raw clip stamp, e.g. 20261008_140301")
    ap.add_argument("--pass1-cache", type=Path, default=ROOT / "outputs" / "pass1_eval" / "yolo26n-pose_kpts")
    ap.add_argument("--pass2-cache", type=Path, required=True, help="eval_two_pass.py pose_<model> folder")
    ap.add_argument("--tcn", type=Path, required=True)
    ap.add_argument("--pass2-name", default="YOLO26x v2 (fine-tuned, w8a32 TFLite)")
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "labels.csv")
    ap.add_argument("--arm-labels", type=Path, default=ROOT / "outputs" / "yolo26x_v2" / "labels")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "pipeline_video")
    return ap.parse_args()


def probs(tcn, k):
    """Ensemble-mean AH/BR probabilities (2, T) plus the app's decoded events."""
    x = P.features(k)
    return np.mean([tcn._run(m, x) for m in tcn.models], 0), tcn.predict(x)


def text(img, s, org, colour=(255, 255, 255), size=0.7, thick=2):
    # drop shadow at the same thickness: a thicker outline is spaced differently and leaves ghost letters
    x, y = org
    for dx, dy in ((2, 2), (-1, -1), (2, -1), (-1, 2)):
        cv2.putText(img, s, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, size, colour, thick, cv2.LINE_AA)


def banner(img, title, sub=""):
    cv2.rectangle(img, (0, 0), (W, 70 if sub else 44), (20, 20, 20), -1)
    text(img, title, (14, 30), (255, 255, 255), 0.8)
    if sub:
        text(img, sub, (14, 60), (200, 200, 200), 0.6, 1)


def dashed(img, x, y0, y1, colour):
    for y in range(y0, y1, 8):
        cv2.line(img, (x, y), (x, min(y + 4, y1)), colour, 1)


def chart_row(img, y0, h, lo, hi, title, p=None, events=(), truth=(), window=None, cursor=None, note=""):
    """One probability row over frames lo..hi (inclusive, raw 0-based)."""
    x0, x1 = 70, W - 20
    X = lambda f: int(x0 + (f - lo) / max(1, hi - lo) * (x1 - x0))
    Y = lambda v: int(y0 + h - 8 - v * (h - 34))
    cv2.rectangle(img, (x0, y0 + 26), (x1, y0 + h - 8), (40, 40, 40), -1)
    if window:
        cv2.rectangle(img, (X(window[0]), y0 + 26), (X(window[1]), y0 + h - 8), (70, 60, 40), -1)
    text(img, title, (x0, y0 + 18), (230, 230, 230), 0.55, 1)
    text(img, f"{lo + 1}", (x0 - 8, y0 + h + 10), GREY, 0.4, 1)
    text(img, f"{hi + 1}", (x1 - 30, y0 + h + 10), GREY, 0.4, 1)
    for f, _ in truth:
        dashed(img, X(f), y0 + 26, y0 + h - 8, (255, 255, 255))
    if p is not None:
        for row, c in ((0, AH_C), (1, BR_C)):
            pts = np.array([[X(lo + i), Y(v)] for i, v in enumerate(p[row])], np.int32)
            cv2.polylines(img, [pts], False, c, 2, cv2.LINE_AA)
    for f, name, c in events:
        cv2.line(img, (X(f), y0 + 26), (X(f), y0 + h - 8), c, 2)
        text(img, name, (min(X(f) + 4, x1 - 120), y0 + 44 if name.startswith("AH") else y0 + 62), c, 0.5, 1)
    if cursor is not None and lo <= cursor <= hi:
        cv2.line(img, (X(cursor), y0 + 26), (X(cursor), y0 + h - 8), (255, 255, 255), 1)
    if note:
        text(img, note, (x0 + 10, y0 + h // 2 + 14), GREY, 0.6, 1)


def legend(img, y):
    items = [("AH prob", AH_C), ("BR prob", BR_C), ("true AH/BR (dashed)", (255, 255, 255)),
             ("pass-2 window", (70, 60, 40))]
    x = 70
    for s, c in items:
        cv2.rectangle(img, (x, y - 10), (x + 18, y), c, -1)
        text(img, s, (x + 24, y), (200, 200, 200), 0.45, 1)
        x += 60 + 9 * len(s)


def main():
    a = parse_args()
    for k in ("raw_dir", "pass1_cache", "pass2_cache", "tcn", "labels", "arm_labels", "out_dir"):
        setattr(a, k, E.resolve(getattr(a, k)))
    # human events and arm points, through eval_two_pass so the frame mapping is the same
    with a.labels.open(newline="") as fh:
        row = next(r for r in csv.DictReader(fh) if Path(r["clip"]).stem.removesuffix("_trim") == a.clip)
    job = E.load_jobs(SimpleNamespace(labels=a.labels, splits=[row["split"]], arm_labels=a.arm_labels,
                                      raw_dir=a.raw_dir))
    job = next(j for j in job if j["stamp"] == a.clip)
    true_ah, true_br = job["ah"], job["br"]
    gt_angles = {f: E.elbow_angle(p) for f, p in job["gt_arm"].items()}
    gt_ext = E.extension(gt_angles, true_ah, true_br)

    tcn = P.Tcn(a.tcn)
    k1 = np.load(a.pass1_cache / f"{a.clip}.npz")["kpts"]
    T = len(k1)
    p1, ev1 = probs(tcn, k1)
    rough_ah, rough_br = ev1["ah"], ev1["br"]
    if ev1["ahScore"] < P.MIN_SCORE or ev1["brScore"] < P.MIN_SCORE:
        raise SystemExit(f"pass 1 rejects this clip (scores {ev1['ahScore']:.2f}, {ev1['brScore']:.2f})")
    ws, we = max(0, rough_ah - P.MARGIN), min(T - 1, rough_br + P.MARGIN)
    z = np.load(a.pass2_cache / f"{a.clip}.npz")
    k2, done = z["kpts"], z["done"]
    if not done[ws:we + 1].all():
        raise SystemExit("pass-2 cache does not cover the window; run eval_two_pass.py with this model first")
    p2, ev2 = probs(tcn, k2[ws:we + 1])
    ah, br = ws + ev2["ah"], ws + ev2["br"]
    angles = {f: E.elbow_angle(k2[f, E.ARM, :2]) for f in range(ws, we + 1)}
    ext = E.extension(angles, ah, br)
    arm_vis = float(np.nanmean(k2[ws:we + 1, E.ARM, 2]))
    print(f"{job['clip']}: rough AH/BR {rough_ah + 1}/{rough_br + 1}, window {ws + 1}-{we + 1}, final "
          f"{ah + 1}/{br + 1} (true {true_ah + 1}/{true_br + 1}), ext {ext:.2f} (human {gt_ext:.2f}), arm vis {arm_vis:.3f}")

    cap = cv2.VideoCapture(str(a.raw_dir / f"{a.clip}.mp4"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    cap.release()
    T = min(T, len(frames))

    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{job['player']}_{a.clip}_pipeline"
    tmp = a.out_dir / f"{name}.raw.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H + CH))
    truth1 = [(true_ah, "AH"), (true_br, "BR")]
    rough_events = [(rough_ah, f"AH rough {rough_ah + 1} ({rough_ah - true_ah:+d})", AH_C),
                    (rough_br, f"BR rough {rough_br + 1} ({rough_br - true_br:+d})", BR_C)]
    final_events = [(ah, f"AH final {ah + 1} ({ah - true_ah:+d})", AH_C),
                    (br, f"BR final {br + 1} ({br - true_br:+d})", BR_C)]

    def chart(stage, cursor=None):
        c = np.full((CH, W, 3), 15, np.uint8)
        chart_row(c, 6, 120, 0, T - 1, "Pass 1 TCN on YOLO26n keypoints, whole clip",
                  p1 if stage >= 1 else None, rough_events if stage >= 1 else (), truth1,
                  (ws, we) if stage >= 1 else None, cursor if stage == 0 else None,
                  "" if stage >= 1 else "TCN runs once every frame has a pose...")
        chart_row(c, 136, 120, ws, we, f"Pass 2 TCN on YOLO26x keypoints, window {ws + 1}-{we + 1} only",
                  p2 if stage >= 3 else None, final_events if stage >= 3 else (),
                  [t for t in truth1 if ws <= t[0] <= we], None, cursor if stage == 2 else None,
                  "" if stage >= 3 else ("waiting for pass 1" if stage < 2 else "running YOLO26x on the window..."))
        legend(c, CH - 6)
        return c

    def write(img, ch, n=1):
        out = np.vstack([img, ch])
        for _ in range(n):
            vw.write(out)

    # inset crop around the bowler over the window (fixed, so it doesn't jump)
    cx0, cy0, cw, chh = E.crop_box([k2[ws:we + 1, :, :2].reshape(-1, 2)], 1920, 1080, pad=0.2)
    IW, IH = 300, int(300 * chh / cw)

    def inset(img, f):
        x0, y0, w, h = (int(v * S) for v in (cx0, cy0, cw, chh))
        z = cv2.resize(frames[f][y0:y0 + h, x0:x0 + w], (IW, IH))
        k = k2[f].copy()
        k[:, :2] = (k[:, :2] - [cx0, cy0]) * (IW / cw)
        E.draw_pose(z, k, BIG, 1.0, thick=2)
        if f in job["gt_arm"]:
            E.draw_gt(z, (job["gt_arm"][f] - [cx0, cy0]) * (IW / cw), 1.0)
        cv2.rectangle(z, (0, 0), (IW - 1, IH - 1), (255, 255, 255), 2)
        img[80:80 + IH, W - IW - 12:W - 12] = z

    bar = tqdm(total=T + (we - ws + 1), desc="render", unit="fr")
    # 1. title
    t = frames[0].copy()
    t[:] = (t * 0.35).astype(np.uint8)
    text(t, "MOVX two-pass pipeline", (60, 200), (255, 255, 255), 1.4, 3)
    text(t, f"{job['player']}  {a.clip}.mp4  ({row['split']} bowler: never used for training or model choice)",
         (60, 260), (220, 220, 220), 0.7, 2)
    text(t, "Pass 1:  YOLO26n pose on every frame  ->  TCN  ->  rough AH / BR", (60, 340), NANO, 0.75, 2)
    text(t, f"Pass 2:  {a.pass2_name} on rough AH-60 .. BR+60  ->  TCN  ->  final AH / BR",
         (60, 385), BIG, 0.75, 2)
    text(t, "Extension = elbow angle at BR  -  smallest elbow angle between AH and BR (bowling arm, red)",
         (60, 430), (220, 220, 220), 0.65, 2)
    text(t, "White rings = human-labelled shoulder / elbow / wrist (AH-2 .. BR+2)", (60, 470), (220, 220, 220), 0.65, 2)
    write(t, chart(-1), FPS * 4)

    # 2. pass 1 over the whole clip
    for f in range(T):
        img = frames[f].copy()
        E.draw_pose(img, k1[f], NANO, S, thick=2)
        banner(img, f"PASS 1  |  YOLO26n on every frame   frame {f + 1}/{T}",
               "largest person = bowler; the TCN needs the whole sequence, so it runs after the last frame")
        write(img, chart(0, f))
        bar.update()

    # 3. pass-1 TCN result
    img = frames[rough_br].copy()
    E.draw_pose(img, k1[rough_br], NANO, S, thick=2)
    banner(img, f"PASS 1 TCN  |  rough AH {rough_ah + 1} ({rough_ah - true_ah:+d}),  rough BR {rough_br + 1} "
                f"({rough_br - true_br:+d})   scores {ev1['ahScore']:.2f} / {ev1['brScore']:.2f}",
           f"pass-2 window = rough AH-{P.MARGIN} .. rough BR+{P.MARGIN} = frames {ws + 1}-{we + 1} "
           f"({we - ws + 1} of {T} frames)")
    write(img, chart(1), FPS * 4)

    # 4. pass 2 over the window, half speed
    for f in range(ws, we + 1):
        img = frames[f].copy()
        E.draw_pose(img, k2[f], BIG, S, thick=2)
        if f in job["gt_arm"]:
            E.draw_gt(img, job["gt_arm"][f], S)
        inset(img, f)
        banner(img, f"PASS 2  |  YOLO26x on the window   frame {f + 1}  ({f - ws + 1}/{we - ws + 1})",
               f"elbow angle {angles[f]:.1f} deg" + (f"   (human {gt_angles[f]:.1f})" if f in gt_angles else "")
               + "   half speed")
        write(img, chart(2, f), 2)
        bar.update()
    bar.close()

    # 5. pass-2 TCN result: final AH | BR, cropped to the bowler
    x0, y0, w, h = E.crop_box([k2[ah:br + 1, :, :2].reshape(-1, 2)], 1920, 1080, pad=0.25)
    th = H - 120
    s = th / h
    tiles = []
    full = {}
    cap = cv2.VideoCapture(str(a.raw_dir / f"{a.clip}.mp4"))
    i = 0
    while i <= br:
        ok, fr = cap.read()
        if not ok:
            break
        if i in (ah, br):
            full[i] = fr
        i += 1
    cap.release()
    for f, ev, true in ((ah, "AH", true_ah), (br, "BR", true_br)):
        tile = cv2.resize(full[f][y0:y0 + h, x0:x0 + w], (int(w * s), th))
        k = k2[f].copy()
        k[:, :2] -= [x0, y0]
        E.draw_pose(tile, k, BIG, s, thick=3)
        if f in job["gt_arm"]:
            E.draw_gt(tile, job["gt_arm"][f] - [x0, y0], s)
        tile[:72] = (tile[:72] * 0.3).astype(np.uint8)  # dark band so the labels read over the sky
        text(tile, f"final {ev}: frame {f + 1}  ({f - true:+d} vs human)", (10, 30), AH_C if ev == "AH" else BR_C, 0.65, 2)
        text(tile, f"elbow {angles[f]:.1f} deg" + (f"  (human {gt_angles[f]:.1f})" if f in gt_angles else ""),
             (10, 60), (255, 255, 255), 0.6, 2)
        tiles.append(tile)
    pad = 20
    img = np.full((H, W, 3), 20, np.uint8)
    tw = sum(t.shape[1] for t in tiles) + pad
    x = max(0, (W - tw) // 2)
    for tile in tiles:
        img[100:100 + th, x:x + tile.shape[1]] = tile[:, :min(tile.shape[1], W - x)]
        x += tile.shape[1] + pad
    min_f = min((f for f in range(ah, br + 1) if np.isfinite(angles[f])), key=lambda f: angles[f])
    banner(img, f"PASS 2 TCN  |  final AH {ah + 1} ({ah - true_ah:+d}),  BR {br + 1} ({br - true_br:+d})   "
                f"scores {ev2['ahScore']:.2f} / {ev2['brScore']:.2f}   arm visibility {arm_vis:.2f}",
           f"EXTENSION  {ext:.1f} deg  =  {angles[br]:.1f} at BR  -  {angles[min_f]:.1f} min (frame {min_f + 1})"
           f"      human: {gt_ext:.1f} deg      legal limit 15 deg")
    write(img, chart(3), FPS * 8)
    vw.release()

    out = a.out_dir / f"{name}.mp4"
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-crf", "20",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
        tmp.unlink()
    else:
        tmp.replace(out)
    cv2.imwrite(str(a.out_dir / f"{name}_result.jpg"), np.vstack([img, chart(3)]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"-> {out}")


if __name__ == "__main__":
    main()
