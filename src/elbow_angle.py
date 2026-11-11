"""Elbow angle and elbow extension (FR-M4-02).

The elbow angle is the angle at the elbow between the upper arm (elbow -> shoulder) and the
forearm (elbow -> wrist): 180 deg is a straight arm, smaller values are more flexed. It works on
2D image points or 3D lifted points alike.

Extension follows the agreed definition (report Sec. 2.8 / 5.8):

    E = theta(t_BR) - min_{t_AH <= t <= t_BR} theta(t)

AH and BR are 1-based frame numbers, as in data/labels.csv.
"""
import numpy as np

# COCO-17 indices (YOLO26 / ViTPose output), bowling arm = right arm
COCO_R_ARM = (6, 8, 10)          # shoulder, elbow, wrist
# Human3.6M-17 indices (MotionAGFormer output)
H36M_R_ARM = (14, 15, 16)


def elbow_angle(shoulder, elbow, wrist):
    """Angle in degrees at the elbow for (..., D) arrays, D = 2 or 3. NaN where a limb has zero length."""
    u = np.asarray(shoulder, float) - np.asarray(elbow, float)
    v = np.asarray(wrist, float) - np.asarray(elbow, float)
    nu, nv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(u * v, axis=-1) / (nu * nv)
    cos = np.where((nu > 0) & (nv > 0), np.clip(cos, -1.0, 1.0), np.nan)
    return np.degrees(np.arccos(cos))


def angle_series(joints, arm):
    """theta(t) for a (T, J, D) joint array, given the (shoulder, elbow, wrist) indices."""
    s, e, w = arm
    return elbow_angle(joints[:, s], joints[:, e], joints[:, w])


def extension(theta, ah, br):
    """Return dict(extension, theta_br, theta_min, t_min) for a 1-based [AH, BR] window.

    t_min is the 1-based frame of the minimum angle.
    """
    if not (1 <= ah <= br <= len(theta)):
        raise ValueError(f"need 1 <= AH <= BR <= {len(theta)}, got AH={ah}, BR={br}")
    win = np.asarray(theta[ah - 1:br], float)
    if np.isnan(win).any():
        raise ValueError("elbow angle is undefined on some frame in [AH, BR]")
    i = int(np.argmin(win))
    theta_br = float(win[-1])
    return {"extension": theta_br - float(win[i]), "theta_br": theta_br,
            "theta_min": float(win[i]), "t_min": ah + i}
