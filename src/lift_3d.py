"""Baseline 2D-to-3D lifting with off-the-shelf MotionAGFormer (FR-M4-01, Iteration 2).

Reads the bowler's COCO-17 keypoints from data/yolo26x (or any folder of the same .npz format),
converts them to the Human3.6M-17 layout, lifts them with MotionAGFormer-B trained on Human3.6M
only (no bowling data), and writes root-relative 3D joints per clip to data/lift3d/<run>/.

The 2D stage is not touched: this script only consumes its keypoint files, so a better 2D
model can be swapped in with --pose-dir.

    python src/lift_3d.py fetch                 # clone MotionAGFormer + download weights
    python src/lift_3d.py run                   # all 84 clips, native 240 fps
    python src/lift_3d.py run --stride 4        # ablation: feed 60 fps, interpolate back
    python src/lift_3d.py run --clips p1/20261008_120553_trim.mp4

Output npz per clip: kpts3d (T, 17, 3) root-relative, H36M order, model units (approximately
metres scaled to the 2D normalisation); kpts2d_h36m (T, 17, 3) normalised 2D input (x, y, conf).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from event_labels import DEFAULT_LABELS, natural_key, read_labels  # noqa: E402

THIRD = ROOT / "third_party" / "MotionAGFormer"
REPO_URL = "https://github.com/TaatiTeam/MotionAGFormer.git"
REPO_COMMIT = "4756fd1eb7cc73f0e991f091ff2280e030ab85f3"
# name: (Google Drive id, file, n_layers, dim_feat, n_frames)
WEIGHTS = {
    # MotionAGFormer README, trained on Human3.6M only
    "b-h36m": ("1Iii5EwsFFm9_9lKBUPfN8bV5LmfkNUMP", "motionagformer-b-h36m.pth.tr", 16, 128, 243),
    # AthletePose3D release (non-commercial research licence), fine-tuned on AP3D
    "s-ap3d": ("1IefdQBeaO6Ejpbfi4qvK2SUOupzgLxfJ", "motionagformer-s-ap3d.pth.tr", 26, 64, 81),
    # ours: B fine-tuned on AthletePose3D at 240 fps with detector-style noise (src/finetune_lift.py)
    "b-ap3d240": (None, "motionagformer-b-ap3d240.pth.tr", 16, 128, 243),
    # the three fine-tuned runs of 2026-12-04, kept in git (models/lift3d_ft/)
    "ft-main": (None, "../lift3d_ft/main.pth.tr", 16, 128, 243),   # elbow + bone loss, lr 5e-5
    "ft-run3": (None, "../lift3d_ft/run3.pth.tr", 16, 128, 243),   # elbow loss only, lr 5e-5
    "ft-run4": (None, "../lift3d_ft/run4.pth.tr", 16, 128, 243),   # elbow + bone loss, lr 1e-4
}
CKPT_DIR = ROOT / "models" / "lift3d"
IMG_W, IMG_H = 1920, 1080

# Human3.6M-17: 0 pelvis, 1-3 right hip/knee/ankle, 4-6 left hip/knee/ankle, 7 spine, 8 thorax,
# 9 neck/nose, 10 head, 11-13 left shoulder/elbow/wrist, 14-16 right shoulder/elbow/wrist.
H36M_LEFT = [4, 5, 6, 11, 12, 13]
H36M_RIGHT = [1, 2, 3, 14, 15, 16]
H36M_BONES = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10),
              (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16)]
# COCO -> H36M for the 13 joints that exist in both (as in the MotionAGFormer demo)
_H36M_FROM_COCO = [9, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]
_COCO = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]


# ---------------------------------------------------------------- 2D input

def load_coco(clip, pose_dir):
    """(T, 17, 3) x, y, conf of the bowler (largest person, index 0); gaps filled by interpolation."""
    k = np.load(Path(pose_dir) / (clip.replace("/", "_")[:-4] + ".npz"))["kpts"]
    k = k[:, 0].astype(np.float64) if k.ndim == 4 else k.astype(np.float64)
    T = len(k)
    t = np.arange(T)
    for j in range(17):
        good = ~np.isnan(k[:, j, :2]).any(1)
        if not good.any():
            raise ValueError(f"{clip}: joint {j} never detected")
        if not good.all():
            for d in range(2):
                k[:, j, d] = np.interp(t, t[good], k[good, j, d])
            k[~good, j, 2] = 0.0
    k[..., 2] = np.nan_to_num(k[..., 2])
    return k


def coco_to_h36m(kp):
    """COCO-17 (T, 17, 3) -> H36M-17 (T, 17, 3). Same synthesis of pelvis/spine/thorax/head as the
    MotionAGFormer demo (taken from MHFormer), so the lifter sees inputs in its usual layout."""
    xy, sc = kp[..., :2], kp[..., 2]
    out = np.zeros((len(kp), 17, 2))
    out[:, _H36M_FROM_COCO] = xy[:, _COCO]
    head = np.stack([xy[:, 1:5, 0].mean(1), xy[:, 1:3, 1].sum(1) - xy[:, 0, 1]], 1)
    sh = xy[:, 5:7].mean(1)
    thorax = sh + (xy[:, 0] - sh) / 3
    out[:, 10], out[:, 8] = head, thorax
    out[:, 0] = xy[:, 11:13].mean(1)
    out[:, 7] = xy[:, [5, 6, 11, 12]].mean(1)
    out[:, 9] -= (out[:, 9] - sh) / 4
    out[:, 7, 0] += 2 * (out[:, 7, 0] - out[:, [0, 8], 0].mean(1))
    out[:, 8, 1] -= (xy[:, 1:3, 1].mean(1) - xy[:, 0, 1]) * 2 / 3
    s = np.zeros((len(kp), 17))
    s[:, _H36M_FROM_COCO] = sc[:, _COCO]
    s[:, 0] = sc[:, [11, 12]].mean(1)
    s[:, 8] = sc[:, [5, 6]].mean(1)
    s[:, 7] = s[:, [0, 8]].mean(1)
    s[:, 10] = sc[:, 1:5].mean(1)
    return np.concatenate([out, s[..., None]], -1)


def normalise_screen(kp, w=IMG_W, h=IMG_H):
    out = kp.copy()
    out[..., :2] = kp[..., :2] / w * 2 - [1, h / w]
    return out


def flip(x):
    x = x.copy()
    x[..., 0] *= -1
    x[..., H36M_LEFT + H36M_RIGHT, :] = x[..., H36M_RIGHT + H36M_LEFT, :]
    return x


# ---------------------------------------------------------------- model

def fetch(_args=None):
    if not THIRD.exists():
        THIRD.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", REPO_URL, str(THIRD)], check=True)
    subprocess.run(["git", "-C", str(THIRD), "checkout", "-q", REPO_COMMIT], check=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for gid, name, *_ in WEIGHTS.values():
        if gid and not (CKPT_DIR / name).exists():
            import gdown
            gdown.download(id=gid, output=str(CKPT_DIR / name), quiet=False)
    print("lifter ready:", THIRD, CKPT_DIR)


def load_model(weights="b-h36m"):
    import torch
    sys.path.insert(0, str(THIRD))
    from model.MotionAGFormer import MotionAGFormer
    _, fname, n_layers, dim_feat, n_frames = WEIGHTS[weights]
    model = MotionAGFormer(n_layers=n_layers, dim_in=3, dim_feat=dim_feat, dim_rep=512, dim_out=3, mlp_ratio=4,
                           act_layer=torch.nn.GELU, attn_drop=0.0, drop=0.0, drop_path=0.0,
                           use_layer_scale=True, layer_scale_init_value=1e-5, use_adaptive_fusion=True,
                           num_heads=8, qkv_bias=False, qkv_scale=None, hierarchical=False,
                           num_joints=17, use_temporal_similarity=True, temporal_connection_len=1,
                           use_tcn=False, graph_only=False, neighbour_num=2, n_frames=n_frames)
    sd = torch.load(CKPT_DIR / fname, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd.get("model_pos", sd))
    model.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}, strict=True)
    model.n_frames = n_frames
    return model.eval()


def _windows(T, n):
    """Start indices of n-frame windows (half overlap) covering [0, T); short clips get one padded window."""
    if T <= n:
        return [0]
    starts = list(range(0, T - n + 1, n // 2))
    if starts[-1] != T - n:
        starts.append(T - n)
    return starts


def lift(model, x2d):
    """x2d (T, 17, 3) normalised H36M -> (T, 17, 3) root-relative 3D, flip-averaged."""
    import torch
    T, N_FRAMES = len(x2d), model.n_frames
    acc, cnt = np.zeros((T, 17, 3)), np.zeros(T)
    with torch.no_grad():
        for s in _windows(T, N_FRAMES):
            seg = x2d[s:s + N_FRAMES]
            n = len(seg)
            if n < N_FRAMES:                                   # edge-pad, keep real timing
                seg = np.concatenate([seg, np.repeat(seg[-1:], N_FRAMES - n, 0)])
            inp = torch.from_numpy(np.stack([seg, flip(seg)]).astype(np.float32))
            out = model(inp).numpy()
            y = (out[0] + flip(out[1])) / 2
            acc[s:s + n] += y[:n]
            cnt[s:s + n] += 1
    y = acc / cnt[:, None, None]
    return y - y[:, :1]


def lift_clip(model, clip, pose_dir, stride=1):
    kp = normalise_screen(coco_to_h36m(load_coco(clip, pose_dir)))
    T = len(kp)
    if stride == 1:
        return lift(model, kp), kp
    idx = np.arange(0, T, stride)
    y = lift(model, kp[idx])
    t = np.arange(T)
    full = np.stack([[np.interp(t, idx, y[:, j, d]) for d in range(3)] for j in range(17)])
    return full.transpose(2, 0, 1), kp


def run(args):
    labels, _ = read_labels(DEFAULT_LABELS)
    clips = args.clips or sorted(labels, key=natural_key)
    out_dir = ROOT / "data" / "lift3d" / (args.name or f"motionagformer_{args.weights}_s{args.stride}")
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.weights)
    t0 = time.time()
    for i, clip in enumerate(clips, 1):
        dst = out_dir / (clip.replace("/", "_")[:-4] + ".npz")
        if dst.exists() and not args.overwrite:
            continue
        y, kp = lift_clip(model, clip, args.pose_dir, args.stride)
        np.savez_compressed(dst, kpts3d=y.astype(np.float32), kpts2d_h36m=kp.astype(np.float32))
        print(f"[{i}/{len(clips)}] {clip} T={len(y)}  {time.time() - t0:.0f}s", flush=True)
    print("wrote", out_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    r = sub.add_parser("run")
    r.add_argument("--pose-dir", default=str(ROOT / "data" / "yolo26x"))
    r.add_argument("--weights", default="b-h36m", choices=sorted(WEIGHTS))
    r.add_argument("--stride", type=int, default=1, help="temporal subsampling before lifting")
    r.add_argument("--name", help="output run folder name under data/lift3d/")
    r.add_argument("--clips", nargs="*")
    r.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    fetch(a) if a.cmd == "fetch" else run(a)


if __name__ == "__main__":
    main()
