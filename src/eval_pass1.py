#!/usr/bin/env python3
"""Check whether pass 1 (YOLO26n + TCN) finds the delivery window on the raw clips.

This reuses the dev server's own code (movx_dev_server/movx_pipeline.py), so the pose
model, decoding, bowler choice, TCN, rejection thresholds and window margin are exactly
the ones the app uses:

    pass 1: pose model on every frame -> largest person -> TCN -> rough AH/BR
            reject if no bowler, or if the AH or BR score < MIN_SCORE (0.2)
    window handed to pass 2: rough AH - MARGIN .. rough BR + MARGIN (MARGIN = 60)

A clip PASSES when it is not rejected and the true AH and BR (from data/labels.csv,
shifted from trimmed to raw frame numbers with trim_start_frame) lie inside that window.

Run from the repository root (needs numpy, opencv, ai-edge-litert, tqdm):

    python src/eval_pass1.py --raw-dir ~/Desktop/FYP/data/data/raw
    python src/eval_pass1.py --raw-dir ... --splits val test --workers 4 --threads 4
    python src/eval_pass1.py --raw-dir ... --model yolo26x-pose_int8w.tflite   # same test, other model

Per-clip keypoints are cached, so a rerun (for example after an interruption) only
processes the clips that are missing. Frame numbers in the CSV are 1-based raw-clip frames.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "movx_dev_server"))
import movx_pipeline as P  # noqa: E402

FIELDS = [
    "clip", "player", "split", "raw_file", "raw_frames",
    "true_ah", "true_br", "rough_ah", "rough_br", "err_ah", "err_br",
    "ah_score", "br_score", "ah_spread", "br_spread",
    "window_start", "window_end", "ah_in_window", "br_in_window",
    "margin_before_ah", "margin_after_br", "person_frame_rate",
    "status", "reject_reason", "passed", "seconds",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True, help="folder with the raw <stamp>.mp4 clips")
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "labels.csv")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "movx_dev_server" / "models")
    ap.add_argument("--model", default=P.PASS1, help="pose .tflite used for pass 1 (default: the app's)")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--out", type=Path, help="CSV path (default outputs/pass1_eval/<model>.csv)")
    ap.add_argument("--cache", type=Path, help="keypoint cache dir (default outputs/pass1_eval/<model>_kpts)")
    ap.add_argument("--workers", type=int, default=4, help="parallel clip processes")
    ap.add_argument("--threads", type=int, default=4, help="LiteRT threads per process")
    ap.add_argument("--limit", type=int, help="only the first N clips (smoke test)")
    return ap.parse_args()


def load_jobs(args) -> list[dict]:
    jobs = []
    with args.labels.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row["split"] not in args.splits:
                continue
            raw_name = Path(row["clip"]).name.replace("_trim", "")
            start = int(row["trim_start_frame"])
            jobs.append(dict(
                clip=row["clip"], player=row["player"], split=row["split"],
                raw=str(args.raw_dir / raw_name),
                # trimmed frame k (1-based) is raw frame trim_start + k (1-based)
                true_ah=start + int(row["ah_1based"]), true_br=start + int(row["br_1based"]),
            ))
    missing = [j["raw"] for j in jobs if not Path(j["raw"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} raw clips not found, e.g. {missing[0]}")
    return jobs[: args.limit] if args.limit else jobs


# ---------------------------------------------------------------- worker side

_model = None
_queue = None


def _init(model_path, threads, queue):
    global _model, _queue
    cv2.setNumThreads(1)  # the processes already run in parallel; avoid oversubscription
    _model = P.PoseModel(model_path, threads)
    _queue = queue


def run_pose(job, cache_dir: Path):
    """(T, 17, 3) bowler keypoints for every raw frame, cached on disk."""
    cache = cache_dir / (Path(job["raw"]).stem + ".npz")
    if cache.is_file():
        kpts = np.load(cache)["kpts"]
        _queue.put(len(kpts))
        return kpts, True
    cap = cv2.VideoCapture(job["raw"])
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    kpts, pending = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        kpts.append(P.bowler(_model.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
        pending += 1
        if pending == 16:
            _queue.put(pending)
            pending = 0
    cap.release()
    _queue.put(pending)
    kpts = np.array(kpts, dtype=np.float32).reshape(-1, 17, 3)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, kpts=kpts)
    tmp.replace(cache)  # only complete clips are ever cached
    return kpts, False


def evaluate(task):
    job, cache_dir, tcn_path = task
    t0 = time.time()
    row = {k: "" for k in FIELDS}
    row.update(clip=job["clip"], player=job["player"], split=job["split"],
               raw_file=Path(job["raw"]).name, true_ah=job["true_ah"], true_br=job["true_br"])
    try:
        kpts, _ = run_pose(job, Path(cache_dir))
        total = len(kpts)
        row.update(raw_frames=total, person_frame_rate=round(float(np.mean(~np.isnan(kpts[:, 0, 0]))), 4))
        ev = None
        if total < 60:
            row.update(status="rejected", reject_reason=f"too short ({total} frames)")
        else:
            # Analyzer._events, with the TCN from the same tcn.bin the app ships
            if not np.isnan(kpts[:, P.L_HIP, 0]).all():
                try:
                    ev = P.Tcn(tcn_path).predict(P.features(kpts))
                except ValueError:
                    ev = None
            if ev is None:
                row.update(status="rejected", reject_reason="no bowler found")
        if ev is not None:
            ws, we = max(0, ev["ah"] - P.MARGIN), min(total - 1, ev["br"] + P.MARGIN)  # 0-based
            ah0, br0 = job["true_ah"] - 1, job["true_br"] - 1
            low = ev["ahScore"] < P.MIN_SCORE or ev["brScore"] < P.MIN_SCORE
            ah_in, br_in = ws <= ah0 <= we, ws <= br0 <= we
            row.update(
                rough_ah=ev["ah"] + 1, rough_br=ev["br"] + 1,
                err_ah=ev["ah"] - ah0, err_br=ev["br"] - br0,
                ah_score=round(ev["ahScore"], 4), br_score=round(ev["brScore"], 4),
                ah_spread=ev["ahSpread"], br_spread=ev["brSpread"],
                window_start=ws + 1, window_end=we + 1,
                ah_in_window=ah_in, br_in_window=br_in,
                margin_before_ah=ah0 - ws, margin_after_br=we - br0,
                status="rejected" if low else "ok",
                reject_reason=f"low TCN score (< {P.MIN_SCORE})" if low else "",
            )
    except Exception as exc:  # one bad clip must not stop the run
        row.update(status="error", reject_reason=f"{type(exc).__name__}: {exc}")
    row["passed"] = row["status"] == "ok" and row["ah_in_window"] is True and row["br_in_window"] is True
    row["seconds"] = round(time.time() - t0, 1)
    return row


# ---------------------------------------------------------------- main

def frame_count(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def summarise(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    lines = [f"clips: {len(rows)} | passed: {sum(r['passed'] for r in rows)} "
             f"| rejected: {sum(r['status'] == 'rejected' for r in rows)} "
             f"| errors: {sum(r['status'] == 'error' for r in rows)}"]
    if ok:
        ah = np.abs([r["err_ah"] for r in ok])
        br = np.abs([r["err_br"] for r in ok])
        lines.append(f"rough AH |error| frames: mean {ah.mean():.1f}, median {np.median(ah):.0f}, max {ah.max()}")
        lines.append(f"rough BR |error| frames: mean {br.mean():.1f}, median {np.median(br):.0f}, max {br.max()}")
        for tol in (5, 10, 30):
            lines.append(f"  both within ±{tol:>2} frames: {np.sum((ah <= tol) & (br <= tol))}/{len(ok)}")
        lines.append(f"smallest margin before AH: {min(r['margin_before_ah'] for r in ok)} frames, "
                     f"after BR: {min(r['margin_after_br'] for r in ok)} frames")
    for split in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        if part:
            lines.append(f"  {split:5s}: {sum(r['passed'] for r in part)}/{len(part)} passed")
    failed = [r for r in rows if not r["passed"]]
    for r in failed:
        lines.append(f"  FAIL {r['clip']}: {r['status']} {r['reject_reason']} "
                     f"(err AH {r['err_ah']}, BR {r['err_br']})")
    return "\n".join(lines)


def main():
    args = parse_args()
    model_path = args.models_dir / args.model
    tcn_path = args.models_dir / "tcn.bin"
    for path in (model_path, tcn_path):
        if not path.is_file():
            raise SystemExit(f"missing {path}")
    tag = Path(args.model).stem
    out = args.out or ROOT / "outputs" / "pass1_eval" / f"{tag}.csv"
    cache_dir = args.cache or ROOT / "outputs" / "pass1_eval" / f"{tag}_kpts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)

    jobs = load_jobs(args)
    total_frames = sum(frame_count(j["raw"]) for j in jobs)
    print(f"{len(jobs)} clips, {total_frames} frames | model {args.model} | "
          f"{args.workers} workers x {args.threads} threads | cache {cache_dir}")

    queue = mp.get_context("spawn").Queue()
    frame_bar = tqdm(total=total_frames, desc="frames", unit="fr", position=0, dynamic_ncols=True, smoothing=0.05)
    clip_bar = tqdm(total=len(jobs), desc="clips ", unit="clip", position=1, dynamic_ncols=True)

    def pump():
        while True:
            n = queue.get()
            if n is None:
                break
            frame_bar.update(n)
    listener = threading.Thread(target=pump, daemon=True)
    listener.start()

    rows = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, initargs=(str(model_path), args.threads, queue)) as pool:
        tasks = [(j, str(cache_dir), str(tcn_path)) for j in jobs]
        for row in pool.imap_unordered(evaluate, tasks):
            rows.append(row)
            clip_bar.update(1)
            clip_bar.set_postfix(passed=sum(r["passed"] for r in rows), failed=sum(not r["passed"] for r in rows))
    queue.put(None)
    listener.join()
    frame_bar.close()
    clip_bar.close()

    order = {j["clip"]: i for i, j in enumerate(jobs)}
    rows.sort(key=lambda r: order[r["clip"]])
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(summarise(rows))
    print(f"CSV: {out}")


if __name__ == "__main__":
    main()
