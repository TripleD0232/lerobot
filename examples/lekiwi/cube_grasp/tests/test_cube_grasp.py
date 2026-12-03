"""Unit tests for the scripted cube-grasp helpers (no robot needed).

Run: python -m pytest examples/lekiwi/cube_grasp/tests -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion import Waypoint, blend_poses, grasp_waypoints, joint_trajectory  # noqa: E402
from pose_model import (  # noqa: E402
    ARM_JOINTS,
    TeachSample,
    fit_grasp_model,
    fit_pose_model,
    is_within_taught_area,
    load_teach_data,
    save_teach_data,
)
from vision import COLOR_PRESETS, Detection, annotate, detect_cube, stable_detection  # noqa: E402


# ---------------------------------------------------------------- vision
def _image_with_square(rgb_color, center=(200, 120), half=20, shape=(480, 640)):
    img = np.full((*shape, 3), 40, dtype=np.uint8)
    u, v = center
    img[v - half : v + half, u - half : u + half] = rgb_color
    return img


def test_detect_cube_finds_green_square_center():
    img = _image_with_square((0, 200, 0), center=(300, 250))
    det = detect_cube(img, COLOR_PRESETS["green"])
    assert det is not None
    assert det.u == pytest.approx(299.5, abs=1.0)
    assert det.v == pytest.approx(249.5, abs=1.0)


def test_detect_cube_handles_red_hue_wraparound():
    img = _image_with_square((220, 0, 30), center=(100, 100))
    det = detect_cube(img, COLOR_PRESETS["red"])
    assert det is not None
    assert det.u == pytest.approx(99.5, abs=1.0)


def test_detect_cube_returns_none_without_cube():
    img = np.full((480, 640, 3), 40, dtype=np.uint8)
    assert detect_cube(img, COLOR_PRESETS["green"]) is None


def test_detect_cube_ignores_blobs_below_min_area():
    img = _image_with_square((0, 200, 0), half=3)
    assert detect_cube(img, COLOR_PRESETS["green"], min_area=200) is None


def test_detect_cube_returns_none_for_missing_frame():
    assert detect_cube(None, COLOR_PRESETS["green"]) is None


def test_annotate_does_not_mutate_input():
    img = _image_with_square((0, 200, 0))
    original = img.copy()
    det = detect_cube(img, COLOR_PRESETS["green"])
    out = annotate(img, det)
    assert np.array_equal(img, original)
    assert not np.array_equal(out, original)


def test_stable_detection_returns_median_when_enough_hits():
    dets = [Detection(10, 20, 100, (0, 0, 1, 1)), None, Detection(12, 22, 100, (0, 0, 1, 1))]
    dets += [Detection(11, 21, 100, (0, 0, 1, 1))]
    stable = stable_detection(dets, min_hits=3)
    assert (stable.u, stable.v) == (11, 21)


def test_stable_detection_returns_none_when_too_few_hits():
    dets = [Detection(10, 20, 100, (0, 0, 1, 1)), None, None]
    assert stable_detection(dets, min_hits=2) is None


# ---------------------------------------------------------------- pose model
def _pose(u, v, fn):
    return {j: fn(u, v, i) for i, j in enumerate(ARM_JOINTS)}


def test_linear_pose_model_recovers_linear_mapping():
    fn = lambda u, v, i: 0.1 * u - 0.05 * v + i  # noqa: E731
    pts = [(100, 100), (500, 120), (300, 400), (120, 380)]
    model = fit_pose_model(pts, [_pose(u, v, fn) for u, v in pts])
    pred = model.predict(250, 260)
    for i, j in enumerate(ARM_JOINTS):
        assert pred[j] == pytest.approx(fn(250, 260, i), abs=1e-6)


def test_quadratic_pose_model_used_with_enough_points():
    fn = lambda u, v, i: 1e-4 * u * u + 1e-4 * u * v - 0.02 * v + i  # noqa: E731
    pts = [(u, v) for u in (100, 300, 500) for v in (100, 250, 400)]
    model = fit_pose_model(pts, [_pose(u, v, fn) for u, v in pts])
    assert model.degree == 2
    pred = model.predict(220, 330)
    assert pred[ARM_JOINTS[0]] == pytest.approx(fn(220, 330, 0), abs=1e-6)


def test_pose_model_needs_three_points():
    with pytest.raises(ValueError):
        fit_pose_model([(1, 1), (2, 2)], [_pose(1, 1, lambda *_: 0.0)] * 2)


def test_within_taught_area_uses_bbox_with_margin():
    samples = [TeachSample(100, 100, {}, {}), TeachSample(300, 200, {}, {})]
    assert is_within_taught_area(200, 150, samples, margin_px=0)
    assert is_within_taught_area(310, 150, samples, margin_px=20)
    assert not is_within_taught_area(400, 150, samples, margin_px=20)


def test_teach_data_roundtrip(tmp_path):
    hover = {j: float(i) for i, j in enumerate(ARM_JOINTS)}
    grasp = {j: float(i) + 5 for i, j in enumerate(ARM_JOINTS)}
    samples = [TeachSample(1.0, 2.0, hover, grasp)]
    path = tmp_path / "teach.json"
    save_teach_data(path, samples, gripper_closed=3.5)
    loaded, closed = load_teach_data(path)
    assert loaded == samples
    assert closed == 3.5


def test_fit_grasp_model_predicts_hover_and_grasp():
    pts = [(100, 100), (500, 120), (300, 400)]
    samples = [
        TeachSample(u, v, _pose(u, v, lambda u, v, i: u + i), _pose(u, v, lambda u, v, i: v + i))
        for u, v in pts
    ]
    model = fit_grasp_model(samples, gripper_closed=2.0)
    assert model.hover.predict(200, 200)[ARM_JOINTS[0]] == pytest.approx(200)
    assert model.grasp.predict(200, 300)[ARM_JOINTS[0]] == pytest.approx(300)
    assert model.gripper_closed == 2.0


# ---------------------------------------------------------------- motion
A = {"j1": 0.0, "j2": 10.0}
B = {"j1": 10.0, "j2": -10.0}


def test_blend_poses_endpoints_and_midpoint():
    assert blend_poses(A, B, 0.0) == A
    assert blend_poses(A, B, 1.0) == B
    assert blend_poses(A, B, 0.5) == {"j1": 5.0, "j2": 0.0}


def test_joint_trajectory_length_endpoints_and_monotonic():
    traj = joint_trajectory(A, B, duration_s=1.0, fps=30)
    assert len(traj) == 30
    assert traj[-1] == B
    j1 = [p["j1"] for p in traj]
    assert all(b >= a for a, b in zip(j1, j1[1:], strict=False))


def test_grasp_waypoints_sequence_and_gripper():
    home = {"arm_gripper.pos": 50.0, "j": 0.0}
    hover = {"arm_gripper.pos": 80.0, "j": 1.0}
    grasp = {"arm_gripper.pos": 80.0, "j": 2.0}
    wps = grasp_waypoints(home, hover, grasp, gripper_closed=5.0)
    assert [w.name for w in wps] == ["hover", "descend", "close", "lift", "home"]
    assert wps[0].pose == hover
    assert wps[2].pose == {"arm_gripper.pos": 5.0, "j": 2.0}
    assert all(w.pose["arm_gripper.pos"] == 5.0 for w in wps[2:])
    assert all(isinstance(w, Waypoint) and w.duration_s > 0 for w in wps)


def test_grasp_waypoints_with_release_puts_cube_back():
    home = {"arm_gripper.pos": 50.0}
    hover = {"arm_gripper.pos": 80.0}
    grasp = {"arm_gripper.pos": 80.0}
    wps = grasp_waypoints(home, hover, grasp, gripper_closed=5.0, release=True)
    names = [w.name for w in wps]
    assert names == ["hover", "descend", "close", "lift", "place", "release", "retreat", "home"]
    assert wps[-1].pose == home
