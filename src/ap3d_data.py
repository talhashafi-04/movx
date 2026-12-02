"""Turn the AthletePose3D 3D training set into compact 240 fps sequences for lifter fine-tuning.

Input : pose_3d_v3/train.pkl and valid.pkl from the AthletePose3D release (pose_3d.zip;
        non-commercial research licence, cite Yeung et al. 2025).
Output: data/ap3d/ap3d_240fps.npz with, per split, every video's joints concatenated:
        <split>_x   (N, 17, 3) float16  H36M joints in normalised image space
                                         (x, y: /w*2 - [1, h/w]; z: /w*2), as MotionAGFormer expects
        <split>_off (V+1,)      int64    start offset of each video in <split>_x
        <split>_act (V,)        str      motion group (fs / rm / tnf)

AP3D is recorded at 60 and 120 fps; our clips are 240 fps. Each video is linearly upsampled to
240 fps so a 243-frame training window covers the same ~1 s of motion as on our clips.

    python src/ap3d_data.py --src data/ap3d/pose_3d_v3
"""
import argparse
import gc
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGET_FPS = 240.0


def convert(pkl_path):
    with open(pkl_path, "rb") as f:
        recs = pickle.load(f)
    by_vid = {}
    for r in recs:
        by_vid.setdefault(r["videoid"], []).append(r)
    del recs
    gc.collect()
    xs, offs, acts = [], [0], []
    for vid in sorted(by_vid):
        rs = sorted(by_vid[vid], key=lambda r: r["imageid"])
        w, h, fps = rs[0]["video_width"], rs[0]["video_height"], float(rs[0]["fps"])
        j = np.stack([np.asarray(r["joint_3d_image"], np.float64) for r in rs])     # (T, 17, 3) px
        j[..., :2] = j[..., :2] / w * 2 - [1, h / w]
        j[..., 2] = j[..., 2] / w * 2
        T = len(j)
        n = int(round((T - 1) * TARGET_FPS / fps)) + 1
        t_src, t_new = np.arange(T), np.linspace(0, T - 1, n)
        up = np.empty((n, 17, 3))
        for a in range(17):
            for d in range(3):
                up[:, a, d] = np.interp(t_new, t_src, j[:, a, d])
        xs.append(up.astype(np.float16))
        offs.append(offs[-1] + n)
        acts.append(rs[0]["action"])
    return np.concatenate(xs), np.array(offs), np.array(acts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "data" / "ap3d" / "pose_3d_v3"))
    ap.add_argument("--out", default=str(ROOT / "data" / "ap3d" / "ap3d_240fps.npz"))
    a = ap.parse_args()
    out = {}
    for split, name in (("train", "train.pkl"), ("valid", "valid.pkl")):
        x, off, act = convert(Path(a.src) / name)
        out.update({f"{split}_x": x, f"{split}_off": off, f"{split}_act": act})
        print(f"{split}: {len(off) - 1} videos, {len(x)} frames at 240 fps", flush=True)
        gc.collect()
    np.savez(a.out, **out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
