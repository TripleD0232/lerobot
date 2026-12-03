"""Tests for the replay helpers (no robot needed)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from replay import STOP_BASE, action_from_values, ramp_to_pose  # noqa: E402

NAMES = ["arm_shoulder_pan.pos", "arm_gripper.pos", "x.vel", "y.vel", "theta.vel"]


def test_action_from_values_maps_names_to_floats():
    action = action_from_values(NAMES, [10, 50.5, 0.1, 0, 0])
    assert action == {"arm_shoulder_pan.pos": 10.0, "arm_gripper.pos": 50.5, "x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0}
    assert all(isinstance(v, float) for v in action.values())


def test_action_from_values_rejects_length_mismatch():
    with pytest.raises(ValueError):
        action_from_values(NAMES, [1.0, 2.0])


def test_ramp_ends_at_target_with_base_stopped():
    start = {"arm_shoulder_pan.pos": 0.0, "arm_gripper.pos": 0.0}
    target = {"arm_shoulder_pan.pos": 30.0, "arm_gripper.pos": 90.0, "x.vel": 0.2}
    steps = ramp_to_pose(start, target, duration_s=1.0, fps=30)
    assert len(steps) == 30
    assert steps[-1]["arm_shoulder_pan.pos"] == pytest.approx(30.0)
    assert steps[-1]["arm_gripper.pos"] == pytest.approx(90.0)
    assert all(s[k] == 0.0 for s in steps for k in STOP_BASE)  # base never moves while ramping
    pan = [s["arm_shoulder_pan.pos"] for s in steps]
    assert all(b >= a for a, b in zip(pan, pan[1:], strict=False))


def test_ramp_uses_target_for_joints_missing_in_start():
    steps = ramp_to_pose({}, {"arm_gripper.pos": 40.0}, duration_s=0.5, fps=30)
    assert all(s["arm_gripper.pos"] == 40.0 for s in steps)
