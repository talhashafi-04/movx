#!/usr/bin/env python3
"""Score YOLO pose checkpoints on what movx needs, against the pretrained model.

For every checkpoint (the pretrained weights plus each saved epoch of each run):

  movx (split val by default; images and human labels from the v2 dataset)
    misses             frames where no person was detected
    arm_nme            mean shoulder/elbow/wrist error / bowler-box diagonal (detected frames)
    shoulder/elbow/wrist_nme   the same, per joint
    pck05, pck10       share of arm points within 0.05 / 0.10 of the diagonal (misses count as wrong)
    elbow_mae_deg      per-frame elbow-angle error, in degrees   <- main selection metric
    ext_mae_deg        per-clip elbow-extension error: angle at BR minus the smallest angle
                       between AH and BR (ICC-style extension), in degrees
    ext_bias_deg       mean signed extension error (+ = overestimates extension)
    other_nme          drift of the 14 non-arm joints from their labels (the pretrained
                       model's own predictions), i.e. how much the rest of the body moved
    arm_conf           mean predicted confidence of the arm keypoints (the app rejects < 0.4)
  COCO val2017 subset (forgetting check)
    coco_pose_map, coco_box_map   mAP50-95

The bowler is the largest detected person, as in the app. Results are appended to the CSV
after every checkpoint, so an interrupted run resumes where it stopped.

    python src/eval_pose_checkpoints.py --runs runs/pose/outputs/runs/x_v2_freeze runs/pose/outputs/runs/x_v2_full
    python src/eval_pose_checkpoints.py --split test --checkpoints yolo26x-pose.pt path/to/epochN.pt
"""
from __future__ import annotations

import argparse
import csv
import gc
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
ARM = [6, 8, 10]  # right shoulder, elbow, wrist
OTHER = [i for i in range(17) if i not in ARM]
STEM_RE = re.compile(r"^(p\d+)_(\d{8}_\d{6})_f(\d+)$")
FIELDS = ["checkpoint", "run", "epoch", "split", "images", "misses", "arm_nme", "shoulder_nme",
          "elbow_nme", "wrist_nme", "pck05", "pck10", "elbow_mae_deg", "ext_mae_deg",
          "ext_bias_deg", "ext_clips", "other_nme", "arm_conf", "coco_pose_map", "coco_box_map",
          "seconds"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], type=Path, help="run dirs; every weights/epoch*.pt is scored")
    ap.add_argument("--checkpoints", nargs="*", default=[], help="extra checkpoint paths")
    ap.add_argument("--pretrained", default="yolo26x-pose.pt", help="baseline; '' to skip")
    ap.add_argument("--dataset", type=Path, default=ROOT / "outputs" / "yolo26x_v2")
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "labels.csv")
    ap.add_argument("--coco", type=Path, default=ROOT / "outputs" / "coco_pose_val" / "dataset.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", type=Path, help="CSV (default outputs/x_v2_eval/<split>.csv)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="detection threshold, as the app")
    ap.add_argument("--max-coco-drop", type=float, default=0.02,
                    help="selection guard: allowed COCO pose mAP drop vs pretrained")
    return ap.parse_args()


def elbow_angle(p: np.ndarray) -> float:
    a, b = p[0] - p[1], p[2] - p[1]
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float("nan") if d == 0 else float(np.degrees(np.arccos(np.clip(a @ b / d, -1, 1))))


def collect(args) -> list[tuple[str, str, str]]:
    """(path, run, epoch) for every checkpoint to score."""
    items = []
    if args.pretrained:
        items.append((args.pretrained, "pretrained", ""))
    for run in args.runs:
        epochs = sorted((run / "weights").glob("epoch*.pt"), key=lambda p: int(p.stem[5:]))
        if not epochs:
            raise SystemExit(f"no epoch*.pt in {run / 'weights'}")
        # Ultralytics names checkpoints from 0; report 1-based epochs, as results.csv does
        items += [(str(p), run.name, str(int(p.stem[5:]) + 1)) for p in epochs]
    items += [(c, Path(c).parent.parent.name, Path(c).stem) for c in args.checkpoints]
    return items


def load_events(path: Path) -> dict[str, tuple[int, int]]:
    events = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            key = f"{row['player']}_{Path(row['clip']).stem.removesuffix('_trim')}"
            events[key] = (int(row["ah_1based"]), int(row["br_1based"]))
    return events


def movx_metrics(model, args, events) -> dict:
    images = sorted((args.dataset / "images" / args.split).glob("p*.jpg"))
    if not images:
        raise SystemExit(f"no movx images in {args.dataset / 'images' / args.split}")
    nme, joint = [], defaultdict(list)
    other, angle_err, conf = [], [], []
    pck05 = pck10 = misses = 0
    gt_angle, pred_angle = defaultdict(dict), defaultdict(dict)
    def predictions():
        # A list source is inferred as one batch, whatever batch= says, so chunk it here.
        for start in range(0, len(images), args.batch):
            chunk = [str(p) for p in images[start:start + args.batch]]
            yield from model.predict(chunk, imgsz=args.imgsz, conf=args.conf, device=0,
                                     half=True, verbose=False)

    for result in predictions():
        stem = Path(result.path).stem
        clip, frame = STEM_RE.match(stem).group(1, 2), int(STEM_RE.match(stem).group(3))
        clip = f"{clip[0]}_{clip[1]}"
        # line 1 is always the bowler; extra lines are bystanders
        first = (args.dataset / "labels" / args.split / f"{stem}.txt").read_text().split("\n")[0]
        values = np.array(first.split(), dtype=np.float64)
        h, w = result.orig_shape
        gt = values[5:].reshape(17, 3)
        gt_xy = gt[:, :2] * [w, h]
        diagonal = float(np.linalg.norm(values[3:5] * [w, h]))
        gt_angle[clip][frame] = elbow_angle(gt_xy[ARM])
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            misses += 1
            continue
        boxes = result.boxes.xyxy.cpu().numpy()
        i = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
        pred = result.keypoints.xy[i].cpu().numpy()
        err = np.linalg.norm(pred[ARM] - gt_xy[ARM], axis=1) / diagonal
        nme.append(err.mean())
        for name, e in zip(("shoulder", "elbow", "wrist"), err):
            joint[name].append(e)
        pck05 += int((err <= 0.05).sum())
        pck10 += int((err <= 0.10).sum())
        visible = [j for j in OTHER if gt[j, 2] > 0]
        if visible:
            other.append(float(np.mean(np.linalg.norm(pred[visible] - gt_xy[visible], axis=1)) / diagonal))
        pred_angle[clip][frame] = elbow_angle(pred[ARM])
        angle_err.append(abs(pred_angle[clip][frame] - gt_angle[clip][frame]))
        if result.keypoints.conf is not None:
            conf.append(float(result.keypoints.conf[i].cpu().numpy()[ARM].mean()))

    ext_err = []
    for clip, (ah, br) in events.items():
        if clip not in gt_angle:
            continue
        span = range(ah, br + 1)
        if not all(f in pred_angle[clip] for f in span):
            continue  # a missed frame inside AH..BR: no extension for this clip
        g = gt_angle[clip][br] - min(gt_angle[clip][f] for f in span)
        p = pred_angle[clip][br] - min(pred_angle[clip][f] for f in span)
        ext_err.append(p - g)
    total = len(images) * 3
    mean = lambda v: round(float(np.nanmean(v)), 5) if len(v) else ""
    return dict(images=len(images), misses=misses, arm_nme=mean(nme),
                shoulder_nme=mean(joint["shoulder"]), elbow_nme=mean(joint["elbow"]),
                wrist_nme=mean(joint["wrist"]), pck05=round(pck05 / total, 4),
                pck10=round(pck10 / total, 4), elbow_mae_deg=mean(angle_err),
                ext_mae_deg=mean(np.abs(ext_err)), ext_bias_deg=mean(ext_err),
                ext_clips=len(ext_err), other_nme=mean(other), arm_conf=mean(conf))


def coco_metrics(model, args, tag) -> dict:
    metrics = model.val(data=str(args.coco), split="val", imgsz=args.imgsz, batch=args.batch,
                        device=0, half=True, plots=False, verbose=False,
                        project=str(args.out.parent / "coco_val_runs"), name=tag, exist_ok=True)
    r = metrics.results_dict
    return dict(coco_pose_map=round(r["metrics/mAP50-95(P)"], 4), coco_box_map=round(r["metrics/mAP50-95(B)"], 4))


def select(rows, max_drop):
    base = next((r for r in rows if r["run"] == "pretrained"), None)
    cands = [r for r in rows if r["run"] != "pretrained" and r["elbow_mae_deg"] != ""]
    if base:
        cands = [r for r in cands if int(r["misses"]) <= int(base["misses"])
                 and float(r["coco_pose_map"]) >= float(base["coco_pose_map"]) - max_drop]
    return base, min(cands, key=lambda r: float(r["elbow_mae_deg"]), default=None)


def main():
    args = parse_args()
    args.out = args.out or ROOT / "outputs" / "x_v2_eval" / f"{args.split}.csv"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    events = load_events(args.labels)
    items = collect(args)

    done = set()
    if args.out.is_file():
        with args.out.open(newline="") as fh:
            done = {r["checkpoint"] for r in csv.DictReader(fh)}
    else:
        with args.out.open("w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=FIELDS).writeheader()
    todo = [it for it in items if it[0] not in done]
    print(f"{len(items)} checkpoints, {len(done)} already scored, {len(todo)} to go -> {args.out}", flush=True)

    for n, (path, run, epoch) in enumerate(todo, 1):
        t0 = time.time()
        model = YOLO(path)
        row = dict(checkpoint=path, run=run, epoch=epoch, split=args.split)
        row.update(movx_metrics(model, args, events))
        row.update(coco_metrics(model, args, f"{run}_e{epoch or 0}"))
        row["seconds"] = round(time.time() - t0, 1)
        with args.out.open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=FIELDS).writerow(row)
        print(f"[{n}/{len(todo)}] {run} e{epoch or '-'}: elbow {row['elbow_mae_deg']:.2f} deg, "
              f"ext {row['ext_mae_deg'] if row['ext_mae_deg'] == '' else round(row['ext_mae_deg'], 2)} deg, "
              f"arm NME {row['arm_nme']:.4f}, PCK@.05 {row['pck05']:.3f}, misses {row['misses']}, "
              f"COCO pose {row['coco_pose_map']:.3f} ({row['seconds']:.0f}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    with args.out.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    base, best = select(rows, args.max_coco_drop)
    print("\nSelection: lowest elbow-angle MAE, no more misses than pretrained, "
          f"COCO pose mAP within {args.max_coco_drop} of pretrained")
    for label, r in (("pretrained", base), ("selected", best)):
        if r:
            print(f"  {label:10s} {r['run']} e{r['epoch'] or '-'}: elbow {float(r['elbow_mae_deg']):.2f} deg, "
                  f"ext MAE {r['ext_mae_deg']} deg, arm NME {r['arm_nme']}, COCO pose {r['coco_pose_map']}"
                  f"  [{r['checkpoint']}]")
    if base and not best:
        print("  no fine-tuned checkpoint passed the guards")


if __name__ == "__main__":
    main()
