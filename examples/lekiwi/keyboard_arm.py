"""Keyboard control of the LeKiwi arm joints, adapted from Ekumen-OS/lekiwi `ArmTeleop`.

Each pressed key nudges one joint per control tick. Arm joints are in degrees; the gripper uses
lerobot's 0 (closed) .. 100 (open) range, the same on the real robot and in `cube_grasp/sim_host.py`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

# joint -> (increase key, decrease key)
ARM_KEYS: dict[str, tuple[str, str]] = {
    "arm_shoulder_pan.pos": ("t", "g"),
    "arm_shoulder_lift.pos": ("y", "h"),
    "arm_elbow_flex.pos": ("u", "j"),
    "arm_wrist_flex.pos": ("i", "k"),
    "arm_wrist_roll.pos": ("o", "l"),
    "arm_gripper.pos": ("p", ";"),  # open, close
}

JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "arm_shoulder_pan.pos": (-110.0, 110.0),
    "arm_shoulder_lift.pos": (-100.0, 100.0),
    "arm_elbow_flex.pos": (-95.0, 95.0),
    "arm_wrist_flex.pos": (-95.0, 95.0),
    "arm_wrist_roll.pos": (-160.0, 160.0),
    "arm_gripper.pos": (0.0, 100.0),
}

JOINT_STEP_DEG = 1.0  # per tick: 30 deg/s at 30 FPS
GRIPPER_STEP = 3.0  # per tick: full open/close in ~1.1 s at 30 FPS

HELP = """Arm (keyboard):
  shoulder_pan  t / g    shoulder_lift y / h    elbow_flex u / j
  wrist_flex    i / k    wrist_roll    o / l    gripper    p open / ; close"""


def _clamp(joint: str, value: float) -> float:
    low, high = JOINT_LIMITS[joint]
    return min(max(value, low), high)


def clamp_pose(pose: Mapping[str, float]) -> dict[str, float]:
    """Returns a copy of the arm pose with every joint inside JOINT_LIMITS."""
    return {joint: _clamp(joint, float(pose[joint])) for joint in ARM_KEYS}


def step_arm_pose(pose: Mapping[str, float], pressed_keys: Collection[str]) -> dict[str, float]:
    """Returns a new arm pose moved one tick according to the pressed keys."""
    new_pose = {}
    for joint, (plus, minus) in ARM_KEYS.items():
        step = GRIPPER_STEP if joint == "arm_gripper.pos" else JOINT_STEP_DEG
        delta = (step if plus in pressed_keys else 0.0) - (step if minus in pressed_keys else 0.0)
        new_pose[joint] = _clamp(joint, pose[joint] + delta)
    return new_pose
