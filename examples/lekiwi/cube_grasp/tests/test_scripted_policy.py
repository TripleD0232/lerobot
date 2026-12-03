"""Tests for the scripted grasp policy, the IK helpers and the episode randomization (no sim needed)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion import GRIPPER_KEY  # noqa: E402
from scripted_policy import (  # noqa: E402
    ARM_KEYS,
    STOP_BASE,
    CubePlacement,
    GraspPoses,
    is_lifted,
    plan_actions,
    sample_cube_placement,
    sample_home_pose,
)
from sim_ik import face_yaws, gripper_axes  # noqa: E402

HOME = {
    "arm_shoulder_pan.pos": 0.0,
    "arm_shoulder_lift.pos": -95.0,
    "arm_elbow_flex.pos": 90.0,
    "arm_wrist_flex.pos": 70.0,
    "arm_wrist_roll.pos": 0.0,
    GRIPPER_KEY: 0.0,
}


def _pose(pan: float) -> dict[str, float]:
    return {**HOME, "arm_shoulder_pan.pos": pan, "arm_shoulder_lift.pos": 30.0, "arm_elbow_flex.pos": 40.0}


def _poses() -> GraspPoses:
    return GraspPoses(hover=_pose(10.0), pre_grasp=_pose(11.0), grasp=_pose(12.0), lift=_pose(13.0))


# ------------------------------------------------------------------ IK helpers
def test_face_yaws_cover_the_four_cube_faces():
    yaws = face_yaws(0.3)
    assert len(yaws) == 4
    assert np.allclose(np.diff(yaws), np.pi / 2)
    assert yaws[0] == pytest.approx(0.3)


def test_gripper_axes_top_down_are_orthonormal():
    approach, closing = gripper_axes(yaw=0.7, radial=np.array([1.0, 0.0, 0.0]), tilt=0.0)
    assert approach == pytest.approx([0.0, 0.0, -1.0])
    assert closing == pytest.approx([np.cos(0.7), np.sin(0.7), 0.0])
    assert approach @ closing == pytest.approx(0.0)


def test_gripper_axes_tilted_keep_closing_axis_perpendicular():
    approach, closing = gripper_axes(yaw=0.2, radial=np.array([0.0, 1.0, 0.0]), tilt=np.radians(30))
    assert np.linalg.norm(approach) == pytest.approx(1.0)
    assert np.linalg.norm(closing) == pytest.approx(1.0)
    assert approach @ closing == pytest.approx(0.0, abs=1e-9)
    assert approach[1] > 0  # tilted away from the robot, along the radial direction


# ------------------------------------------------------------------ randomization
def test_cube_placement_within_bounds_and_reproducible():
    rng = np.random.default_rng(0)
    placements = [sample_cube_placement(rng) for _ in range(200)]
    xs = [p.x for p in placements]
    ys = [p.y for p in placements]
    assert min(xs) >= 0.18 and max(xs) <= 0.28
    assert min(ys) >= -0.10 and max(ys) <= 0.10
    assert all(-np.pi / 4 <= p.yaw <= np.pi / 4 for p in placements)
    again = sample_cube_placement(np.random.default_rng(0))
    assert again == placements[0]


def test_home_pose_jitter_is_small():
    rng = np.random.default_rng(1)
    for _ in range(50):
        pose = sample_home_pose(rng, HOME, jitter_deg=4.0)
        for key in ARM_KEYS:
            assert abs(pose[key] - HOME[key]) <= 4.0
        assert pose[GRIPPER_KEY] == HOME[GRIPPER_KEY]


def test_cube_placement_is_frozen():
    placement = CubePlacement(0.2, 0.0, 0.1)
    with pytest.raises(AttributeError):
        placement.x = 0.3


# ------------------------------------------------------------------ plan
def test_plan_actions_shape_and_base_stopped():
    actions = plan_actions(HOME, _poses(), gripper_open=50.0, gripper_closed=0.0, fps=30)
    assert len(actions) > 30 * 8  # several seconds of motion
    expected_keys = set(ARM_KEYS) | {GRIPPER_KEY} | set(STOP_BASE)
    assert all(set(a) == expected_keys for a in actions)
    assert all(a[k] == 0.0 for a in actions for k in STOP_BASE)


def test_plan_actions_visits_grasp_closed_then_lifts():
    poses = _poses()
    actions = plan_actions(HOME, poses, gripper_open=50.0, gripper_closed=0.0, fps=30)
    pans = [a["arm_shoulder_pan.pos"] for a in actions]
    grips = [a[GRIPPER_KEY] for a in actions]
    grasp_idx = pans.index(12.0)
    assert grips[grasp_idx] == pytest.approx(50.0)  # arrives at the grasp pose open
    close_idx = next(i for i in range(grasp_idx, len(grips)) if grips[i] == 0.0)
    assert pans[close_idx] == 12.0  # closes without moving
    assert 13.0 in pans[close_idx:]  # then lifts
    assert actions[-1]["arm_shoulder_pan.pos"] == 13.0  # holds the cube up at the end
    assert actions[-1][GRIPPER_KEY] == 0.0


def test_plan_actions_does_not_mutate_inputs():
    poses = _poses()
    home = dict(HOME)
    plan_actions(home, poses, gripper_open=50.0, gripper_closed=0.0, fps=30)
    assert home == HOME
    assert poses == _poses()


def test_plan_actions_time_scales_change_length():
    base = plan_actions(HOME, _poses(), gripper_open=50.0, gripper_closed=0.0, fps=30)
    slow = plan_actions(HOME, _poses(), 50.0, 0.0, 30, time_scales=[1.5] * 8)
    assert len(slow) == pytest.approx(1.5 * len(base), abs=8)
    assert slow[-1] == base[-1]
    with pytest.raises(ValueError):
        plan_actions(HOME, _poses(), 50.0, 0.0, 30, time_scales=[1.0, 1.0])


# ------------------------------------------------------------------ success check
def test_is_lifted():
    assert is_lifted(start_z=-0.084, current_z=-0.02, min_lift_m=0.04)
    assert not is_lifted(start_z=-0.084, current_z=-0.07, min_lift_m=0.04)
