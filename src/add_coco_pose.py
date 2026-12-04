#!/usr/bin/env python3
"""Mix COCO person-keypoint images into a movx YOLO pose dataset, and build a COCO
validation set to check that fine-tuning does not make the model forget general poses.

Only the needed images are downloaded, one by one, instead of the 18 GB train2017 archive.
COCO uses the same 17 keypoints in the same order as the movx labels, so the labels are a
direct conversion. Selection is seeded, so every machine builds the same files.

Run from the repository root, after build_yolo_pose_dataset.py:

    # add COCO train2017 images to the training split (default: 15% of the final train set)
    python src/add_coco_pose.py train --dataset outputs/yolo26x_v2
    # standalone COCO val2017 set for the forgetting check
    python src/add_coco_pose.py val --output outputs/coco_pose_val --count 500

Downloads are cached in outputs/coco_cache (about 250 MB of annotations plus the images).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMAGE_URL = "http://images.cocodataset.org/{split}/{name}"
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
SEED = 42


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    train = sub.add_parser("train", help="add COCO train2017 images to an existing dataset's train split")
    train.add_argument("--dataset", type=Path, required=True)
    group = train.add_mutually_exclusive_group()
    group.add_argument("--fraction", type=float, default=0.15, help="COCO share of the final train split")
    group.add_argument("--count", type=int, help="exact number of COCO images instead of --fraction")
    val = sub.add_parser("val", help="build a standalone COCO val2017 dataset")
    val.add_argument("--output", type=Path, required=True)
    val.add_argument("--count", type=int, default=500)
    val.add_argument("--overwrite", action="store_true")
    for p in (train, val):
        p.add_argument("--cache", type=Path, default=ROOT / "outputs" / "coco_cache")
        p.add_argument("--max-people", type=int, default=4,
                       help="skip crowded images: at most this many annotated people")
        p.add_argument("--min-keypoints", type=int, default=10,
                       help="at least one person must have this many labelled keypoints")
    return ap.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def download(url: str, dest: Path) -> Path:
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as fh:
        total = int(response.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name, leave=False) as bar:
            while chunk := response.read(1 << 20):
                fh.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)
    return dest


def load_annotations(cache: Path, split: str) -> dict:
    member = f"annotations/person_keypoints_{split}.json"
    extracted = cache / member
    if not extracted.is_file():
        archive = download(ANNOTATIONS_URL, cache / "annotations_trainval2017.zip")
        with zipfile.ZipFile(archive) as zf:
            zf.extract(member, cache)
    return json.loads(extracted.read_text())


def select_images(coco: dict, count: int, max_people: int, min_keypoints: int) -> list[tuple[dict, list]]:
    by_image: dict[int, list] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    candidates = []
    for image in sorted(coco["images"], key=lambda im: im["id"]):
        anns = by_image.get(image["id"], [])
        # crowd regions contain unlabelled people, which would train as background
        if not anns or any(a["iscrowd"] for a in anns) or len(anns) > max_people:
            continue
        if max(a["num_keypoints"] for a in anns) < min_keypoints:
            continue
        candidates.append((image, anns))
    if count > len(candidates):
        raise SystemExit(f"asked for {count} images but only {len(candidates)} match the filters")
    return random.Random(SEED).sample(candidates, count)


def yolo_label(image: dict, anns: list) -> str:
    w, h = image["width"], image["height"]
    lines = []
    for a in anns:
        x, y, bw, bh = a["bbox"]
        if bw < 1 or bh < 1:
            continue
        values = [0, (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h]
        k = a["keypoints"]
        for i in range(17):
            kx, ky, v = k[3 * i: 3 * i + 3]
            values += [kx / w, ky / h, int(v)] if v > 0 else [0.0, 0.0, 0]
        lines.append(" ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in values))
    return "\n".join(lines) + "\n"


def fetch_images(selected, coco_split: str, cache: Path) -> None:
    def one(item):
        image = item[0]
        path = download(IMAGE_URL.format(split=coco_split, name=image["file_name"]),
                        cache / coco_split / image["file_name"])
        if cv2.imread(str(path)) is None:  # truncated download: retry once
            path.unlink()
            download(IMAGE_URL.format(split=coco_split, name=image["file_name"]), path)
    with ThreadPoolExecutor(8) as pool:
        list(tqdm(pool.map(one, selected), total=len(selected), desc=f"COCO {coco_split} images", unit="img"))


def write_split(selected, coco_split: str, cache: Path, root: Path, split: str) -> list[dict]:
    rows = []
    for image, anns in selected:
        stem = f"coco_{Path(image['file_name']).stem}"
        img_out = root / "images" / split / f"{stem}.jpg"
        lbl_out = root / "labels" / split / f"{stem}.txt"
        shutil.copy2(cache / coco_split / image["file_name"], img_out)
        lbl_out.write_text(yolo_label(image, anns))
        rows.append({"image": str(img_out.relative_to(root)), "label": str(lbl_out.relative_to(root)),
                     "split": split, "player": "coco", "clip": f"coco/{coco_split}",
                     "frame_1based": image["id"], "origin": "coco", "annotation_source": "coco"})
    return rows


def add_train(args) -> None:
    dataset = resolve(args.dataset)
    summary_path = dataset / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary.get("origins", {}).get("coco"):
        raise SystemExit(f"{dataset} already contains COCO images; rebuild the dataset first")
    movx_train = summary["split_images"]["train"]
    count = args.count if args.count is not None else round(movx_train * args.fraction / (1 - args.fraction))
    cache = resolve(args.cache)
    coco = load_annotations(cache, "train2017")
    selected = select_images(coco, count, args.max_people, args.min_keypoints)
    fetch_images(selected, "train2017", cache)
    rows = write_split(selected, "train2017", cache, dataset, "train")

    with (dataset / "manifest.csv").open("a", newline="") as fh:
        csv.DictWriter(fh, fieldnames=list(rows[0])).writerows(rows)
    summary["images"] += len(rows)
    summary["split_images"]["train"] += len(rows)
    summary["origins"]["coco"] = len(rows)
    summary["coco"] = {"split": "train2017", "images": len(rows), "seed": SEED,
                       "max_people": args.max_people, "min_keypoints": args.min_keypoints}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"added {len(rows)} COCO images: train is now {summary['split_images']['train']} "
          f"({len(rows) / summary['split_images']['train']:.1%} COCO)")


def build_val(args) -> None:
    output = resolve(args.output)
    if output.exists():
        if not args.overwrite:
            raise SystemExit(f"{output} exists; pass --overwrite")
        shutil.rmtree(output)
    for kind in ("images", "labels"):
        (output / kind / "val").mkdir(parents=True)
    cache = resolve(args.cache)
    coco = load_annotations(cache, "val2017")
    selected = select_images(coco, args.count, args.max_people, args.min_keypoints)
    fetch_images(selected, "val2017", cache)
    rows = write_split(selected, "val2017", cache, output, "val")
    (output / "dataset.yaml").write_text("\n".join([
        f"path: {json.dumps(str(output.resolve()))}",
        "train: images/val  # unused; Ultralytics requires the key",
        "val: images/val",
        "kpt_shape: [17, 3]",
        f"flip_idx: {FLIP_IDX}",
        "names:",
        "  0: person",
        "",
    ]))
    (output / "summary.json").write_text(json.dumps(
        {"images": len(rows), "split": "val2017", "seed": SEED,
         "max_people": args.max_people, "min_keypoints": args.min_keypoints}, indent=2) + "\n")
    print(f"built {len(rows)} COCO val images in {output}")


if __name__ == "__main__":
    args = parse_args()
    add_train(args) if args.mode == "train" else build_val(args)
