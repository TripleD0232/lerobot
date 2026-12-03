"""Scripted "grab the cube" policy: turns a few IK poses into a 30 FPS stream of LeKiwi actions.

Pure functions only (no simulator), so the plan and the episode randomization are unit tested.
Sequence: rest at home -> hover above the cube (opening) -> pre-grasp -> grasp -> close -> lift -> hold.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from motion import GRIPPER_KEY, Waypoint, joint_trajectory

ARM_KEYS = (
    "arm_shoulder_pan.pos",
    "arm_shoulder_lift.pos",
    "arm_elbow_flex.pos",
    "arm_wrist_flex.pos",
    "arm_wrist_roll.pos",
)
STOP_BASE = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
# Rest pose of the user's recordings (leader arm folded), within the sim's joint limits.
HOME_POSE = {
    "arm_shoulder_pan.pos": 0.0,
    "arm_shoulder_lift.pos": -98.0,
    "arm_elbow_flex.pos": 92.0,
    "arm_wrist_flex.pos": 70.0,
    "arm_wrist_roll.pos": 0.0,
    GRIPPER_KEY: 0.0,
}
CUBE_X_RANGE = (0.18, 0.28)  # metres in front of the base center
CUBE_Y_RANGE = (-0.10, 0.10)
CUBE_YAW_RANGE = (-np.pi / 4, np.pi / 4)  # a cube looks the same every 90 deg


@dataclass(frozen=True)
class CubePlacement:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class GraspPoses:
    """Arm poses (ARM_KEYS, degrees) from IK; gripper values are set by the plan."""

    hover: Mapping[str, float]
    pre_grasp: Mapping[str, float]
    grasp: Mapping[str, float]
    lift: Mapping[str, float]


def sample_cube_placement(rng: np.random.Generator) -> CubePlacement:
    return CubePlacement(
        x=float(rng.uniform(*CUBE_X_RANGE)),
        y=float(rng.uniform(*CUBE_Y_RANGE)),
        yaw=float(rng.uniform(*CUBE_YAW_RANGE)),
    )


def sample_home_pose(
    rng: np.random.Generator, home: Mapping[str, float], jitter_deg: float
) -> dict[str, float]:
    """`home` with every arm joint nudged by up to +-jitter_deg, so episodes don't all start identically."""
    return {
        k: v + float(rng.uniform(-jitter_deg, jitter_deg)) if k in ARM_KEYS else v for k, v in home.items()
    }


def _arm_pose(pose: Mapping[str, float], gripper: float) -> dict[str, float]:
    return {**{k: float(pose[k]) for k in ARM_KEYS}, GRIPPER_KEY: gripper}


def grasp_plan(
    home: Mapping[str, float], poses: GraspPoses, gripper_open: float, gripper_closed: float
) -> list[Waypoint]:
    return [
        Waypoint("rest", _arm_pose(home, home[GRIPPER_KEY]), 0.5),
        Waypoint("hover", _arm_pose(poses.hover, gripper_open), 2.0),
        Waypoint("pre_grasp", _arm_pose(poses.pre_grasp, gripper_open), 1.0),
        Waypoint("grasp", _arm_pose(poses.grasp, gripper_open), 1.0),
        Waypoint("close", _arm_pose(poses.grasp, gripper_closed), 0.8),
        Waypoint("squeeze", _arm_pose(poses.grasp, gripper_closed), 0.3),
        Waypoint("lift", _arm_pose(poses.lift, gripper_closed), 1.5),
        Waypoint("hold", _arm_pose(poses.lift, gripper_closed), 1.0),
    ]


def plan_actions(
    home: Mapping[str, float],
    poses: GraspPoses,
    gripper_open: float,
    gripper_closed: float,
    fps: int,
    time_scales: Sequence[float] | None = None,
) -> list[dict[str, float]]:
    """One action dict per control tick (arm + gripper + stopped base).

    `time_scales` (one factor per waypoint of `grasp_plan`) stretches or shortens each segment.
    """
    waypoints = grasp_plan(home, poses, gripper_open, gripper_closed)
    scales = [1.0] * len(waypoints) if time_scales is None else list(time_scales)
    if len(scales) != len(waypoints):
        raise ValueError(f"Expected {len(waypoints)} time scales, got {len(scales)}")
    actions: list[dict[str, float]] = []
    current = _arm_pose(home, home[GRIPPER_KEY])
    for waypoint, scale in zip(waypoints, scales, strict=True):
        for pose in joint_trajectory(current, waypoint.pose, waypoint.duration_s * scale, fps):
            actions.append({**pose, **STOP_BASE})
        current = waypoint.pose
    return actions


def is_lifted(start_z: float, current_z: float, min_lift_m: float) -> bool:
    return current_z - start_z >= min_lift_m
