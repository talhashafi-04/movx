#!/usr/bin/env python3
"""Save per-clip pose sequences for the TCN, in the same .npz format as data/yolo26x.

Each file is data/<name>/<player>_<clip stem>.npz with
    kpts   (T, P, 17, 3)  x, y, confidence for up to P people, largest box first
    boxes  (T, P, 4)      x0, y0, x1, y1
and NaN where a slot is empty. event_tcn.py reads slot 0 as the bowler.

Two sources:

    # run a PyTorch YOLO pose checkpoint over the trimmed clips (GPU)
    python src/extract_pose.py model --weights path/to/epoch12.pt --out data/yolo26x_ft

    # cut the app's pass-1 keypoints (cached by eval_pass1.py on the raw clips) down to the
    # trimmed-clip frames, so the TCN can also learn from exactly what pass 1 feeds it
    python src/extract_pose.py raw-cache --cache outputs/pass1_eval/yolo26n-pose_kpts --out data/yolo26n_tflite

Existing output files are skipped, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    model = sub.add_parser("model", help="run a YOLO pose .pt over the trimmed clips")
    model.add_argument("--weights", required=True)
    model.add_argument("--videos", type=Path, default=ROOT / "trimmed")
    model.add_argument("--imgsz", type=int, default=640)
    model.add_argument("--conf", type=float, default=0.25, help="detection threshold, as the app")
    model.add_argument("--batch", type=int, default=8, help="frames per inference call")
    model.add_argument("--people", type=int, default=3, help="person slots kept per frame")
    raw = sub.add_parser("raw-cache", help="slice eval_pass1.py raw-clip keypoints to the trimmed frames")
    raw.add_argument("--cache", type=Path, required=True)
    for p in (model, raw):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--labels", type=Path, default=ROOT / "data" / "labels.csv")
    return ap.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def read_rows(labels: Path) -> list[dict]:
    with labels.open(newline="") as fh:
        return list(csv.DictReader(fh))


def out_name(clip: str) -> str:
    return clip.replace("/", "_")[:-4] + ".npz"  # p1/20261008_120553_trim.mp4 -> p1_20261008_120553_trim.npz


def frames_to_arrays(results, people):
    kpts = np.full((len(results), people, 17, 3), np.nan)
    boxes = np.full((len(results), people, 4), np.nan)
    for t, r in enumerate(results):
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float64)
        kp = r.keypoints.data.cpu().numpy().astype(np.float64)  # (n, 17, 3): x, y, conf
        order = np.argsort(-(xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]))[:people]
        boxes[t, :len(order)] = xyxy[order]
        kpts[t, :len(order)] = kp[order]
    return kpts, boxes


def run_model(args) -> None:
    from ultralytics import YOLO

    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_rows(resolve(args.labels)) if not (out / out_name(r["clip"])).is_file()]
    model = YOLO(args.weights)
    total = sum(int(r["frame_count"]) for r in rows)
    bar = tqdm(total=total, unit="fr", desc="frames", dynamic_ncols=True)
    for row in rows:
        cap = cv2.VideoCapture(str(resolve(args.videos) / row["clip"]))
        if not cap.isOpened():
            raise SystemExit(f"cannot open {row['clip']}")
        kpts, boxes, chunk = [], [], []

        def flush():
            results = model.predict(chunk, imgsz=args.imgsz, conf=args.conf, device=0, half=True, verbose=False)
            k, b = frames_to_arrays(results, args.people)
            kpts.append(k)
            boxes.append(b)
            bar.update(len(chunk))
            chunk.clear()

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            chunk.append(frame)
            if len(chunk) == args.batch:
                flush()
        if chunk:
            flush()
        cap.release()
        kpts, boxes = np.concatenate(kpts), np.concatenate(boxes)
        if len(kpts) != int(row["frame_count"]):
            raise SystemExit(f"{row['clip']}: decoded {len(kpts)} frames, labels.csv says {row['frame_count']}")
        tmp = out / (out_name(row["clip"])[:-4] + ".tmp.npz")
        np.savez_compressed(tmp, kpts=kpts, boxes=boxes)
        tmp.replace(out / out_name(row["clip"]))
        bar.set_postfix(clip=row["clip"])
    bar.close()
    print(f"{len(rows)} clips -> {out}")


def run_raw_cache(args) -> None:
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(resolve(args.labels))
    for row in tqdm(rows, unit="clip"):
        raw_name = Path(row["clip"]).name.replace("_trim", "").replace(".mp4", ".npz")
        raw = np.load(resolve(args.cache) / raw_name)["kpts"].astype(np.float64)  # (T_raw, 17, 3)
        start, count = int(row["trim_start_frame"]), int(row["frame_count"])
        if start + count > len(raw):
            raise SystemExit(f"{row['clip']}: trimmed frames {start}..{start + count - 1} beyond raw {len(raw)}")
        k = raw[start:start + count]
        kpts = np.full((count, 1, 17, 3), np.nan)
        kpts[:, 0] = k
        boxes = np.full((count, 1, 4), np.nan)  # the pass-1 cache keeps keypoints only
        np.savez_compressed(out / out_name(row["clip"]), kpts=kpts, boxes=boxes)
    print(f"{len(rows)} clips -> {out}")


if __name__ == "__main__":
    args = parse_args()
    run_model(args) if args.mode == "model" else run_raw_cache(args)
