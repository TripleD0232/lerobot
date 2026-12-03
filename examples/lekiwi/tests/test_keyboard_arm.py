"""Tests for keyboard arm control (no robot needed).

Run: python -m pytest examples/lekiwi/tests -q
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from keyboard_arm import ARM_KEYS, JOINT_LIMITS, clamp_pose, step_arm_pose  # noqa: E402

POSE = {
    "arm_shoulder_pan.pos": 0.0,
    "arm_shoulder_lift.pos": 10.0,
    "arm_elbow_flex.pos": -5.0,
    "arm_wrist_flex.pos": 0.0,
    "arm_wrist_roll.pos": 0.0,
    "arm_gripper.pos": 50.0,
}


def test_no_keys_keeps_pose():
    assert step_arm_pose(POSE, set()) == POSE


def test_step_does_not_mutate_input():
    original = dict(POSE)
    step_arm_pose(POSE, {ARM_KEYS["arm_shoulder_pan.pos"][0]})
    assert original == POSE


@pytest.mark.parametrize("joint", [j for j in POSE if j != "arm_gripper.pos"])
def test_joint_keys_move_one_step_each_way(joint):
    plus, minus = ARM_KEYS[joint]
    assert step_arm_pose(POSE, {plus})[joint] == pytest.approx(POSE[joint] + 1.0)
    assert step_arm_pose(POSE, {minus})[joint] == pytest.approx(POSE[joint] - 1.0)


def test_gripper_uses_percent_step():
    opened = step_arm_pose(POSE, {ARM_KEYS["arm_gripper.pos"][0]})
    closed = step_arm_pose(POSE, {ARM_KEYS["arm_gripper.pos"][1]})
    assert opened["arm_gripper.pos"] == pytest.approx(53.0)
    assert closed["arm_gripper.pos"] == pytest.approx(47.0)


def test_gripper_limits_are_0_to_100():
    assert JOINT_LIMITS["arm_gripper.pos"] == (0.0, 100.0)
    near_open = {**POSE, "arm_gripper.pos": 99.0}
    assert step_arm_pose(near_open, {ARM_KEYS["arm_gripper.pos"][0]})["arm_gripper.pos"] == 100.0
    near_closed = {**POSE, "arm_gripper.pos": 1.0}
    assert step_arm_pose(near_closed, {ARM_KEYS["arm_gripper.pos"][1]})["arm_gripper.pos"] == 0.0


def test_opposite_keys_cancel():
    plus, minus = ARM_KEYS["arm_elbow_flex.pos"]
    assert step_arm_pose(POSE, {plus, minus}) == POSE


def test_clamp_pose_limits_start_pose_from_robot():
    wild = {**POSE, "arm_shoulder_pan.pos": 500.0, "arm_gripper.pos": -20.0}
    clamped = clamp_pose(wild)
    assert clamped["arm_shoulder_pan.pos"] == JOINT_LIMITS["arm_shoulder_pan.pos"][1]
    assert clamped["arm_gripper.pos"] == 0.0


def test_arm_keys_do_not_clash_with_base_keys():
    base_keys = {"w", "s", "a", "d", "z", "x", "r", "f", "q"}
    arm_keys = {k for pair in ARM_KEYS.values() for k in pair}
    assert not arm_keys & base_keys
    assert len(arm_keys) == 12
