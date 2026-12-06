#!/usr/bin/env python3
"""Run the full movx two-pass pipeline on raw clips and compare model configurations.

Each configuration is a pass-2 pose model plus a TCN (tcn.bin). Everything else is the
dev server's own code (movx_dev_server/movx_pipeline.py), so this is what the app does:

    pass 1: YOLO26n on every raw frame -> TCN -> rough AH/BR (reject if score < 0.2)
    pass 2: config's pose model on rough AH-60 .. rough BR+60 -> config's TCN -> final AH/BR
            (reject if the bowler is lost or the mean arm confidence < 0.4)

Per clip and configuration it reports event errors against data/labels.csv and the elbow
extension (angle at BR minus the smallest angle between AH and BR) against the human-labelled
arm points: once end to end (predicted events, predicted pose) and once with the true events
(pose error only). Pass-1 keypoints come from eval_pass1.py's cache; pass-2 keypoints are
cached per model, so adding a configuration only runs what is missing.

A pose model may also be a YOLO .pt checkpoint, run on the GPU through Ultralytics with the
app's thresholds (use --workers 1); TFLite files run on the CPU exactly as on the server.

    python src/eval_two_pass.py --raw-dir ~/Desktop/FYP/data/data/raw \\
        --config existing:movx_dev_server/models/yolo26x-pose_int8w.tflite:movx_dev_server/models/tcn.bin \\
        --config new:outputs/export_v2/yolo26x-pose-movx-v2_w8a32.tflite:outputs/export_v2/tcn.bin

Also renders side-by-side overlay videos and AH/BR stills for --render clips (default: one clip
per bowler, the one where the first two configurations' extension estimates differ most).
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "movx_dev_server"))
import movx_pipeline as P  # noqa: E402

ARM = [P.R_SHOULDER, P.R_ELBOW, P.R_WRIST]
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
COLOURS = [(255, 170, 0), (0, 200, 255), (200, 0, 255), (0, 255, 120)]  # BGR per config


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--config", action="append", required=True, help="name:pose.tflite:tcn.bin")
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "labels.csv")
    ap.add_argument("--arm-labels", type=Path, default=ROOT / "outputs" / "yolo26x_v2" / "labels",
                    help="dataset labels/ folder with the human arm points (line 1 = bowler)")
    ap.add_argument("--pass1-cache", type=Path, default=ROOT / "outputs" / "pass1_eval" / "yolo26n-pose_kpts")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "two_pass_eval")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--render", nargs="*", help="clip stamps to render, e.g. 135423; default: auto")
    ap.add_argument("--no-render", action="store_true")
    return ap.parse_args()


def resolve(p) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


def elbow_angle(p):
    a, b = p[0] - p[1], p[2] - p[1]
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float("nan") if not np.isfinite(d) or d == 0 else float(np.degrees(np.arccos(np.clip(a @ b / d, -1, 1))))


def extension(angles: dict, ah: int, br: int):
    """angle at BR minus the smallest angle in AH..BR (frames are dict keys)."""
    span = [angles.get(f, np.nan) for f in range(ah, br + 1)]
    if not span or not np.isfinite(span[-1]) or not np.isfinite(span).any():
        return float("nan")
    return span[-1] - np.nanmin(span)


# ---------------------------------------------------------------- data

def load_jobs(args):
    jobs = []
    with args.labels.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row["split"] not in args.splits:
                continue
            stamp = Path(row["clip"]).stem.removesuffix("_trim")
            start = int(row["trim_start_frame"])
            gt_arm = {}  # raw 0-based frame -> (3, 2) human shoulder/elbow/wrist
            for t in range(int(row["ah_1based"]) - 2, int(row["br_1based"]) + 3):
                f = args.arm_labels / row["split"] / f"{row['player']}_{stamp}_f{t:04d}.txt"
                v = np.array(f.read_text().split("\n")[0].split(), dtype=np.float64)
                gt_arm[start + t - 1] = v[5:].reshape(17, 3)[ARM, :2] * [1920, 1080]
            jobs.append(dict(clip=row["clip"], player=row["player"], split=row["split"], stamp=stamp,
                             raw=str(args.raw_dir / f"{stamp}.mp4"),
                             ah=start + int(row["ah_1based"]) - 1, br=start + int(row["br_1based"]) - 1,
                             gt_arm=gt_arm))
    for j in jobs:
        cap = cv2.VideoCapture(j["raw"])
        if not cap.isOpened() or (cap.get(3), cap.get(4)) != (1920, 1080):
            raise SystemExit(f"{j['raw']}: missing or not 1920x1080 (label scaling assumes it)")
        cap.release()
    return jobs


# ---------------------------------------------------------------- pass-2 pose, in worker processes

_models, _queue = {}, None


class TorchPose:
    """A YOLO .pt pose model on the GPU with the app's thresholds; detect() matches P.PoseModel."""

    def __init__(self, path):
        from ultralytics import YOLO
        self.model = YOLO(path)

    def detect(self, rgb):
        r = self.model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), imgsz=640, conf=P.CONF, iou=P.IOU,
                               device=0, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        kp = r.keypoints.data.cpu().numpy()
        return [((b[2] - b[0]) * (b[3] - b[1]), k.astype(np.float32)) for b, k in zip(xyxy, kp)]


def _init(paths, threads, queue):
    global _queue
    cv2.setNumThreads(1)
    for tag, path in paths.items():
        _models[tag] = TorchPose(path) if path.endswith(".pt") else P.PoseModel(path, threads)
    _queue = queue


def _pose_task(task):
    raw, tag, frames = task
    want, out = set(frames), {}
    cap = cv2.VideoCapture(raw)
    i, last = 0, max(frames)
    while i <= last:
        ok = cap.grab()
        if not ok:
            break
        if i in want:
            ok, f = cap.retrieve()
            out[i] = P.bowler(_models[tag].detect(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            _queue.put(1)
        i += 1
    cap.release()
    return raw, tag, out


def ensure_pass2_poses(jobs, configs, windows, args):
    """Cache (T, 17, 3) bowler keypoints per clip and pose model; run only missing frames."""
    caches, tasks = {}, []
    for tag, path in {c["tag"]: c["pose"] for c in configs}.items():
        d = args.out_dir / f"pose_{tag}"
        d.mkdir(parents=True, exist_ok=True)
        for j in jobs:
            f = d / f"{j['stamp']}.npz"
            T = j["T"]
            if f.is_file():
                z = np.load(f)
                k, done = z["kpts"], z["done"]
            else:
                k, done = np.full((T, 17, 3), np.nan, np.float32), np.zeros(T, bool)
            caches[(j["raw"], tag)] = (f, k, done)
            need = set()
            for c in configs:
                if c["tag"] == tag and windows[(c["name"], j["stamp"])]:
                    ws, we = windows[(c["name"], j["stamp"])]
                    need.update(range(ws, we + 1))
            missing = sorted(i for i in need if not done[i])
            if missing:
                tasks.append((j["raw"], tag, missing))
    total = sum(len(t[2]) for t in tasks)
    if not total:
        return {key: v[1] for key, v in caches.items()}
    print(f"pass 2: {total} frames to run ({len(tasks)} clip x model jobs)", flush=True)
    queue = mp.get_context("spawn").Queue()
    bar = tqdm(total=total, desc="pass-2 frames", unit="fr", dynamic_ncols=True, smoothing=0.05)
    pump = threading.Thread(target=lambda: [bar.update(n) for n in iter(queue.get, None)], daemon=True)
    pump.start()
    paths = {c["tag"]: str(c["pose"]) for c in configs}
    with mp.get_context("spawn").Pool(args.workers, _init, (paths, args.threads, queue)) as pool:
        for raw, tag, out in pool.imap_unordered(_pose_task, tasks):
            f, k, done = caches[(raw, tag)]
            for i, v in out.items():
                k[i], done[i] = v, True
            np.savez_compressed(f, kpts=k, done=done)
    queue.put(None)
    pump.join()
    bar.close()
    return {key: v[1] for key, v in caches.items()}


# ---------------------------------------------------------------- evaluation

def run_pass1(jobs, configs, tcns, args):
    results, windows = {}, {}
    for j in jobs:
        k1 = np.load(args.pass1_cache / f"{j['stamp']}.npz")["kpts"]
        j["T"] = len(k1)
        for c in configs:
            r = dict(status="ok", reason="")
            ev = None
            if len(k1) < 60:
                r.update(status="rejected", reason="too short")
            elif not np.isnan(k1[:, P.L_HIP, 0]).all():
                try:
                    ev = tcns[c["name"]].predict(P.features(k1))
                except ValueError:
                    ev = None
            if r["status"] == "ok" and ev is None:
                r.update(status="rejected", reason="no bowler")
            elif ev is not None and (ev["ahScore"] < P.MIN_SCORE or ev["brScore"] < P.MIN_SCORE):
                r.update(status="rejected", reason="pass-1 score < 0.2")
            if ev is not None:
                r.update(rough_ah=ev["ah"], rough_br=ev["br"])
            ok = r["status"] == "ok"
            windows[(c["name"], j["stamp"])] = (
                (max(0, ev["ah"] - P.MARGIN), min(len(k1) - 1, ev["br"] + P.MARGIN)) if ok else None)
            results[(c["name"], j["stamp"])] = r
    return results, windows


def run_pass2(jobs, configs, tcns, poses, pass1, windows):
    rows = []
    for j in jobs:
        gt_angles = {f: elbow_angle(p) for f, p in j["gt_arm"].items()}
        gt_ext = extension(gt_angles, j["ah"], j["br"])
        for c in configs:
            r = dict(config=c["name"], clip=j["clip"], player=j["player"], split=j["split"],
                     true_ah=j["ah"] + 1, true_br=j["br"] + 1, gt_extension=round(gt_ext, 2),
                     **{k: v for k, v in pass1[(c["name"], j["stamp"])].items() if k in ("status", "reason")})
            p1 = pass1[(c["name"], j["stamp"])]
            if "rough_ah" in p1:
                r.update(rough_ah=p1["rough_ah"] + 1, rough_br=p1["rough_br"] + 1,
                         rough_err_ah=p1["rough_ah"] - j["ah"], rough_err_br=p1["rough_br"] - j["br"])
            win = windows[(c["name"], j["stamp"])]
            if win:
                ws, we = win
                k = poses[(j["raw"], c["tag"])]
                fine = k[ws:we + 1]
                ev = None
                if not np.isnan(fine[:, P.L_HIP, 0]).all():
                    try:
                        ev = tcns[c["name"]].predict(P.features(fine))
                    except ValueError:
                        ev = None
                arm = fine[:, ARM, 2]
                arm_conf = float(np.nanmean(arm)) if not np.isnan(arm).all() else 0.0
                r["arm_visibility"] = round(arm_conf, 3)
                if ev is None:
                    r.update(status="rejected", reason="bowler lost in pass 2")
                elif arm_conf < P.MIN_ARM_CONF:
                    r.update(status="rejected", reason="arm visibility < 0.4")
                if ev is not None:
                    ah, br = ws + ev["ah"], ws + ev["br"]
                    angles = {f: elbow_angle(k[f, ARM, :2]) for f in range(ws, we + 1)}
                    err = [abs(angles[f] - gt_angles[f]) for f in gt_angles if f in angles and np.isfinite(angles[f])]
                    pred_ext = extension(angles, ah, br)
                    pose_ext = extension(angles, j["ah"], j["br"])
                    r.update(ah=ah + 1, br=br + 1, err_ah=ah - j["ah"], err_br=br - j["br"],
                             ah_score=round(ev["ahScore"], 3), br_score=round(ev["brScore"], 3),
                             extension=round(pred_ext, 2), extension_err=round(pred_ext - gt_ext, 2),
                             extension_true_events=round(pose_ext, 2),
                             extension_true_events_err=round(pose_ext - gt_ext, 2),
                             elbow_mae_deg=round(float(np.mean(err)), 2) if err else "",
                             window_start=ws + 1, window_end=we + 1)
            rows.append(r)
    return rows


def summarise(rows, configs):
    lines = []
    head = (f"{'config':10s} {'split':5s} {'n':>3s} {'ok':>3s} {'AH mae':>7s} {'BR mae':>7s} {'max ev':>6s} "
            f"{'ext MAE':>8s} {'ext bias':>9s} {'ext MAE (true ev)':>18s} {'elbow MAE':>10s} {'arm vis':>8s}")
    lines.append(head)
    for split in ("val", "test", "all"):
        for c in configs:
            rs = [r for r in rows if r["config"] == c["name"] and (split == "all" or r["split"] == split)]
            ok = [r for r in rs if r["status"] == "ok"]
            if not rs:
                continue
            m = lambda k, f=np.mean: f([abs(r[k]) for r in ok if r.get(k, "") != "" and np.isfinite(r[k])]) if ok else float("nan")
            bias = np.mean([r["extension_err"] for r in ok if np.isfinite(r.get("extension_err", np.nan))]) if ok else float("nan")
            maxev = max([max(abs(r["err_ah"]), abs(r["err_br"])) for r in ok], default=float("nan"))
            lines.append(f"{c['name']:10s} {split:5s} {len(rs):3d} {len(ok):3d} {m('err_ah'):7.2f} {m('err_br'):7.2f} "
                         f"{maxev:6.0f} {m('extension_err'):8.2f} {bias:+9.2f} {m('extension_true_events_err'):18.2f} "
                         f"{m('elbow_mae_deg'):10.2f} {np.mean([r['arm_visibility'] for r in ok]) if ok else float('nan'):8.3f}")
        lines.append("")
    rejected = [r for r in rows if r["status"] != "ok"]
    for r in rejected:
        lines.append(f"REJECTED {r['config']} {r['clip']}: {r['reason']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- rendering

def draw_pose(img, k, colour, scale, thick=3):
    if k is None or np.isnan(k[:, 0]).all():
        return
    for a, b in EDGES:
        if np.isfinite(k[[a, b], :2]).all():
            pa, pb = (k[a, :2] * scale).astype(int), (k[b, :2] * scale).astype(int)
            arm = a in ARM and b in ARM
            cv2.line(img, tuple(pa), tuple(pb), (0, 0, 255) if arm else colour, thick + (2 if arm else 0), cv2.LINE_AA)
    for i in range(17):
        if np.isfinite(k[i, :2]).all():
            cv2.circle(img, tuple((k[i, :2] * scale).astype(int)), 5 if i in ARM else 3, colour, -1, cv2.LINE_AA)


def draw_gt(img, pts, scale):
    for p in pts:
        cv2.circle(img, tuple((p * scale).astype(int)), 7, (255, 255, 255), 2, cv2.LINE_AA)


def label(img, text, y, colour=(255, 255, 255), size=0.8):
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 2, cv2.LINE_AA)


def crop_box(points_list, W, H, pad=0.35, aspect=4 / 5):
    pts = np.concatenate([p[np.isfinite(p).all(1)] for p in points_list if p is not None])
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    h = min(max(y1 - y0, (x1 - x0) / aspect) * (1 + 2 * pad), H, W / aspect)  # never larger than the frame
    w = h * aspect
    x0, y0 = int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - h / 2, 0, H - h))
    return x0, y0, int(w), int(h)


def render(job, rows, configs, poses, out_dir):
    by = {r["config"]: r for r in rows if r["clip"] == job["clip"]}
    cfgs = [c for c in configs if by[c["name"]].get("ah")]  # configs that reached final events
    if not cfgs:
        return
    first = min(by[c["name"]]["window_start"] for c in cfgs) - 1
    last = max(by[c["name"]]["window_end"] for c in cfgs) - 1
    cap = cv2.VideoCapture(job["raw"])
    frames = {}
    i = 0
    while i <= last:
        ok = cap.grab()
        if not ok:
            break
        if i >= first:
            frames[i] = cap.retrieve()[1]
        i += 1
    cap.release()
    name = f"{job['player']}_{job['stamp']}"

    # stills: rows = configs + human labels, columns = AH and BR (each config at its own predicted frame)
    tiles = []
    allpts = [poses[(job["raw"], c["tag"])][job["ah"]:job["br"] + 1, :, :2].reshape(-1, 2) for c in cfgs]
    x0, y0, w, h = crop_box(allpts, 1920, 1080)
    th = 560
    s = th / h
    for c, colour in zip(cfgs, COLOURS):
        r = by[c["name"]]
        row = []
        for ev, err_key, ext_key in (("ah", "err_ah", None), ("br", "err_br", "extension")):
            f = r[ev] - 1
            img = frames[f][y0:y0 + h, x0:x0 + w].copy()
            img = cv2.resize(img, (int(w * s), th))
            k = poses[(job["raw"], c["tag"])][f].copy()
            k[:, :2] -= [x0, y0]
            draw_pose(img, k, colour, s)
            gt = job["gt_arm"].get(f)
            if gt is not None:
                draw_gt(img, gt - [x0, y0], s)
            label(img, f"{c['name']} {ev.upper()} f{f + 1} ({r[err_key]:+d} fr)", 32, colour)
            label(img, f"elbow {elbow_angle(k[ARM, :2]):.1f} deg", 64)
            if ext_key:
                label(img, f"ext {r['extension']:.1f} (human {r['gt_extension']:.1f})", 96)
            row.append(img)
        tiles.append(np.hstack(row))
    gt_row = []
    for ev in ("ah", "br"):
        f = job[ev]
        img = cv2.resize(frames[f][y0:y0 + h, x0:x0 + w].copy(), (int(w * s), th))
        draw_gt(img, job["gt_arm"][f] - [x0, y0], s)
        g = job["gt_arm"][f]
        label(img, f"human {ev.upper()} f{f + 1}", 32)
        label(img, f"elbow {elbow_angle(g):.1f} deg", 64)
        gt_row.append(img)
    tiles.append(np.hstack(gt_row))
    cv2.imwrite(str(out_dir / f"{name}_ah_br.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # side-by-side video over the union of the windows, at 15 fps (16x slower than real time)
    panel_w = 960
    s = panel_w / 1920
    vw = cv2.VideoWriter(str(out_dir / f"{name}_side_by_side.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15,
                         (panel_w * len(cfgs), 540))
    for f in range(first, last + 1):
        if f not in frames:
            break
        panels = []
        for c, colour in zip(cfgs, COLOURS):
            r = by[c["name"]]
            img = cv2.resize(frames[f], (panel_w, 540))
            k = poses[(job["raw"], c["tag"])][f]
            if r["window_start"] - 1 <= f <= r["window_end"] - 1:
                draw_pose(img, k, colour, s, thick=2)
            if f in job["gt_arm"]:
                draw_gt(img, job["gt_arm"][f], s)
            label(img, f"{c['name']}  f{f + 1}  elbow {elbow_angle(k[ARM, :2]):.0f} deg", 30, colour, 0.7)
            tags = [t for t, v in (("AH", r["ah"]), ("BR", r["br"])) if v - 1 == f]
            tags += [f"true {t}" for t, v in (("AH", job["ah"]), ("BR", job["br"])) if v == f]
            if tags:
                label(img, "  ".join(tags), 62, (0, 255, 255), 0.8)
            panels.append(img)
        vw.write(np.hstack(panels))
    vw.release()


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    args.raw_dir, args.labels, args.arm_labels = resolve(args.raw_dir), resolve(args.labels), resolve(args.arm_labels)
    args.pass1_cache, args.out_dir = resolve(args.pass1_cache), resolve(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configs = []
    for spec in args.config:
        name, pose, tcn = spec.split(":")
        pose, tcn = resolve(pose), resolve(tcn)
        for p in (pose, tcn):
            if not p.is_file():
                raise SystemExit(f"{name}: missing {p}")
        configs.append(dict(name=name, pose=pose, tcn=tcn, tag=pose.stem))
    tcns = {c["name"]: P.Tcn(c["tcn"]) for c in configs}

    jobs = load_jobs(args)
    print(f"{len(jobs)} clips ({', '.join(args.splits)}), configs: " +
          ", ".join(f"{c['name']} = {c['pose'].name} + {c['tcn'].parent.name}/{c['tcn'].name}" for c in configs))
    pass1, windows = run_pass1(jobs, configs, tcns, args)
    poses = ensure_pass2_poses(jobs, configs, windows, args)
    rows = run_pass2(jobs, configs, tcns, poses, pass1, windows)

    fields = ["config", "clip", "player", "split", "status", "reason", "true_ah", "true_br", "rough_ah",
              "rough_br", "rough_err_ah", "rough_err_br", "window_start", "window_end", "ah", "br", "err_ah",
              "err_br", "ah_score", "br_score", "arm_visibility", "gt_extension", "extension", "extension_err",
              "extension_true_events", "extension_true_events_err", "elbow_mae_deg"]
    with (args.out_dir / "results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    text = summarise(rows, configs)
    (args.out_dir / "summary.txt").write_text(text + "\n")
    print(text)

    if not args.no_render:
        render_dir = args.out_dir / "visuals"
        render_dir.mkdir(exist_ok=True)
        if args.render:
            chosen = [j for j in jobs if j["stamp"].split("_")[1] in args.render or j["stamp"] in args.render]
        else:  # per bowler, the clip where the first two configs' extension estimates differ most
            chosen = []
            a, b = configs[0]["name"], configs[min(1, len(configs) - 1)]["name"]
            for player in dict.fromkeys(j["player"] for j in jobs):
                def gap(j):
                    ra = next(r for r in rows if r["clip"] == j["clip"] and r["config"] == a)
                    rb = next(r for r in rows if r["clip"] == j["clip"] and r["config"] == b)
                    return abs(ra.get("extension", 0) - rb.get("extension", 0)) if ra["status"] == rb["status"] == "ok" else -1
                chosen.append(max((j for j in jobs if j["player"] == player), key=gap))
        for j in tqdm(chosen, desc="rendering", unit="clip"):
            render(j, rows, configs, poses, render_dir)
        print(f"visuals: {render_dir} ({', '.join(j['clip'] for j in chosen)})")
    print(f"CSV: {args.out_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
