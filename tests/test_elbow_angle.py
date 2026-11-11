"""TC-10 (known-answer extension) and TC-09 (lifting output shape) checks.

    python -m pytest tests/        (TC-09 is skipped when the lifter is not fetched)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from elbow_angle import elbow_angle, extension  # noqa: E402


def arm(theta_deg):
    """Shoulder, elbow, wrist with the given elbow angle, in 3D."""
    t = np.radians(theta_deg)
    return np.array([1.0, 0, 0]), np.zeros(3), np.array([np.cos(t), np.sin(t), 0.0])


def test_angle_straight_and_right():
    assert elbow_angle(*arm(180)) == pytest.approx(180)
    assert elbow_angle(*arm(90)) == pytest.approx(90)
    assert elbow_angle([0, 1], [0, 0], [1, 0]) == pytest.approx(90)   # 2D works too


def test_tc10_known_answer():
    # BR angle 170, minimum 158 inside the window -> extension 12 exactly (Appendix C, TC-10)
    theta = np.array([175, 165, 160, 158, 161, 166, 170, 178], float)
    e = extension(theta, ah=2, br=7)
    assert e["extension"] == pytest.approx(12.0)
    assert e["t_min"] == 4 and e["theta_br"] == 170


def test_tc10_minimum_at_ah_gives_br_minus_ah():
    theta = np.array([150, 152, 160, 171], float)
    assert extension(theta, 1, 4)["extension"] == pytest.approx(171 - 150)


def test_frames_outside_window_ignored():
    theta = np.array([100, 160, 165, 170, 90], float)       # 100 and 90 lie outside [AH, BR]
    assert extension(theta, 2, 4)["extension"] == pytest.approx(10)


def test_bad_window_raises():
    with pytest.raises(ValueError):
        extension(np.ones(5), 4, 2)
    with pytest.raises(ValueError):
        extension(np.ones(5), 1, 6)


def test_series_matches_points():
    angles = np.array([150.0, 140.0, 165.0])
    pts = np.stack([np.stack(arm(a)) for a in angles])       # (T, 3 joints, 3)
    from elbow_angle import angle_series
    assert np.allclose(angle_series(pts, (0, 1, 2)), angles)


@pytest.mark.skipif(not (ROOT / "models" / "lift3d" / "motionagformer-b-h36m.pth.tr").exists(),
                    reason="lifter weights not fetched (python src/lift_3d.py fetch)")
def test_tc09_lift_shape_and_root():
    from lift_3d import coco_to_h36m, lift, load_coco, load_model, normalise_screen
    kp = normalise_screen(coco_to_h36m(load_coco("p10/20261008_140933_trim.mp4", ROOT / "data" / "yolo26x")))
    y = lift(load_model(), kp)
    assert y.shape == (len(kp), 17, 3)
    assert np.isfinite(y).all() and np.allclose(y[:, 0], 0)
