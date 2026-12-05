"""Fine-tune MotionAGFormer-B (243 frames, Human3.6M start) on AthletePose3D at 240 fps.

Training data comes from src/ap3d_data.py (data/ap3d/ap3d_240fps.npz). The ground-truth 2D input of
AthletePose3D is a perfect projection of the 3D joints; our input is YOLO26x, which jitters and
sometimes drops the arm. So the 2D input is corrupted on the fly to look like detector output:
per-joint Gaussian noise, temporally smooth drift, occasional joint dropouts with low confidence,
and a confidence channel that falls as the noise grows. Windows are randomly flipped.

Loss: the MotionAGFormer loss (MPJPE + 0.5 scale-normalised MPJPE + 20 velocity) plus two terms
for what we measure: elbow-angle error (both elbows, radians) and bone-length variance over time.

Validation each epoch on AthletePose3D valid (noisy input, fixed seed): MPJPE in normalised units
and mean elbow-angle error in degrees. The best epoch by elbow-angle error is saved.

GPU (Colab T4 or better) is expected; --smoke runs a few steps on CPU to check the wiring.

    python src/finetune_lift.py --epochs 30 --out models/lift3d/motionagformer-b-ap3d240.pth.tr
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lift_3d import CKPT_DIR, H36M_BONES, THIRD, flip, load_model  # noqa: E402

sys.path.insert(0, str(THIRD))
from loss.pose3d import loss_mpjpe, loss_velocity, n_mpjpe  # noqa: E402

N = 243
ELBOWS = ((14, 15, 16), (11, 12, 13))         # right, left (shoulder, elbow, wrist)


# ---------------------------------------------------------------- data

class Windows:
    def __init__(self, x, off, rng):
        self.x, self.rng = x, rng
        self.vids = [(off[i], off[i + 1]) for i in range(len(off) - 1) if off[i + 1] - off[i] >= 30]
        self.w = np.array([b - a for a, b in self.vids], float)
        self.w /= self.w.sum()

    def sample(self):
        a, b = self.vids[self.rng.choice(len(self.vids), p=self.w)]
        if b - a >= N:
            s = self.rng.integers(a, b - N + 1)
            y = self.x[s:s + N].astype(np.float32)
        else:
            y = self.x[a:b].astype(np.float32)
            y = np.concatenate([y, np.repeat(y[-1:], N - len(y), 0)])
        if self.rng.random() < 0.5:
            y = flip(y)
        return y


def corrupt(y, rng):
    """GT 3D window (N, 17, 3) -> detector-like 2D input (N, 17, 3) = x, y, conf."""
    xy = y[..., :2].copy()
    sigma = rng.uniform(0.0, 0.012)                       # up to ~12 px at 1920 wide
    jit = rng.normal(0, 1, xy.shape) * sigma * rng.uniform(0.5, 1.5, (1, 17, 1))
    k = np.ones(9) / 9                                    # smooth drift
    drift = rng.normal(0, 1, xy.shape)
    drift = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, drift) * sigma
    xy += jit + drift
    err = np.linalg.norm(jit + drift, axis=-1)
    conf = np.clip(1.0 - err / 0.03 + rng.normal(0, 0.05, err.shape), 0.05, 1.0)
    for _ in range(rng.poisson(1.0)):                     # dropout bursts on a random joint
        j, s = rng.integers(17), rng.integers(0, N - 1)
        L = rng.integers(1, 12)
        xy[s:s + L, j] += rng.normal(0, 0.04, 2)
        conf[s:s + L, j] = rng.uniform(0.0, 0.3)
    return np.concatenate([xy, conf[..., None]], -1).astype(np.float32)


def batch(win, rng, bs):
    ys = [win.sample() for _ in range(bs)]
    xs = [corrupt(y, rng) for y in ys]
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


# ---------------------------------------------------------------- loss / metrics

def elbow_angles(p):
    out = []
    for s, e, w in ELBOWS:
        u, v = p[..., s, :] - p[..., e, :], p[..., w, :] - p[..., e, :]
        c = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1) + 1e-8)
        out.append(torch.acos(c.clamp(-1 + 1e-6, 1 - 1e-6)))
    return torch.stack(out, -1)


def bone_var(p):
    L = torch.stack([(p[..., a, :] - p[..., b, :]).norm(dim=-1) for a, b in H36M_BONES], -1)
    return (L.std(dim=1) / (L.mean(dim=1) + 1e-8)).mean()


def total_loss(pred, y, a):
    return (loss_mpjpe(pred, y) + 0.5 * n_mpjpe(pred, y) + 20 * loss_velocity(pred, y)
            + a.lambda_elbow * (elbow_angles(pred) - elbow_angles(y)).abs().mean()
            + a.lambda_bone * bone_var(pred))


@torch.no_grad()
def validate(model, win, dev, n_batches, bs):
    rng = np.random.default_rng(123)
    win.rng = rng
    model.eval()
    mp, ang = [], []
    for _ in range(n_batches):
        x, y = batch(win, rng, bs)
        x, y = x.to(dev), y.to(dev)
        y = y - y[..., :1, :]
        p = model(x)
        p = p - p[..., :1, :]
        mp.append((p - y).norm(dim=-1).mean().item())
        ang.append(torch.rad2deg((elbow_angles(p) - elbow_angles(y)).abs()).mean().item())
    model.train()
    return float(np.mean(mp)), float(np.mean(ang))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "ap3d" / "ap3d_240fps.npz"))
    ap.add_argument("--init", default="b-h36m")
    ap.add_argument("--resume", help="checkpoint saved by this script: continue from its weights and keep its best score")
    ap.add_argument("--out", default=str(CKPT_DIR / "motionagformer-b-ap3d240.pth.tr"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=500, help="steps per epoch")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lambda-elbow", type=float, default=0.5)
    ap.add_argument("--lambda-bone", type=float, default=1.0)
    ap.add_argument("--val-batches", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true", help="mixed precision on GPU")
    ap.add_argument("--smoke", action="store_true", help="3 steps, 1 epoch, tiny validation")
    a = ap.parse_args()
    if a.smoke:
        a.epochs, a.steps, a.bs, a.val_batches = 1, 3, 2, 2

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    d = np.load(a.data)
    tr = Windows(d["train_x"], d["train_off"], rng)
    va = Windows(d["valid_x"], d["valid_off"], np.random.default_rng(123))
    print(f"train {len(tr.vids)} videos, valid {len(va.vids)} videos, device {dev}", flush=True)

    model = load_model(a.init)
    start_ep, resumed = 1, None
    if a.resume and Path(a.resume).exists():
        resumed = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resumed["model"])
        start_ep = int(resumed.get("epoch", 0)) + 1
        print(f"resumed {a.resume}: epoch {start_ep - 1}, val elbow err {resumed.get('val_elbow_deg', float('nan')):.2f} deg", flush=True)
    model = model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    use_amp = a.amp and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * a.steps)
    mp0, ang0 = validate(model, va, dev, a.val_batches, a.bs)
    print(f"epoch 0 (start)  val MPJPE {mp0:.4f}  elbow err {ang0:.2f} deg", flush=True)
    best = ang0
    if resumed is not None:                       # never overwrite the saved model with a worse one
        best = min(ang0, float(resumed.get("val_elbow_deg", ang0)))
        for _ in range((start_ep - 1) * a.steps):  # put the LR schedule where it was
            sched.step()
    for ep in range(start_ep, a.epochs + 1):
        t0, run = time.time(), []
        for _ in range(a.steps):
            x, y = batch(tr, rng, a.bs)
            x, y = x.to(dev), y.to(dev)
            y = y - y[..., :1, :]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(x)
            loss = total_loss(pred.float(), y, a)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run.append(loss.item())
        mp, ang = validate(model, va, dev, a.val_batches, a.bs)
        tag = ""
        if ang < best:
            best, tag = ang, "  * saved"
            torch.save({"model": model.state_dict(), "epoch": ep, "val_mpjpe": mp, "val_elbow_deg": ang,
                        "args": vars(a)}, a.out)
        print(f"epoch {ep}  loss {np.mean(run):.4f}  val MPJPE {mp:.4f}  elbow err {ang:.2f} deg  "
              f"{time.time() - t0:.0f}s{tag}", flush=True)
    print(f"best val elbow error {best:.2f} deg (start {ang0:.2f}); checkpoint {a.out}")


if __name__ == "__main__":
    main()
