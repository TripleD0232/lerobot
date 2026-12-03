"""Joint-space motion helpers: pose blending, smooth trajectories and the grasp waypoint sequence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

GRIPPER_KEY = "arm_gripper.pos"


@dataclass(frozen=True)
class Waypoint:
    name: str
    pose: dict[str, float]
    duration_s: float


def blend_poses(start: Mapping[str, float], end: Mapping[str, float], alpha: float) -> dict[str, float]:
    """Linear interpolation per joint: alpha=0 -> start, alpha=1 -> end."""
    return {k: start[k] + (end[k] - start[k]) * alpha for k in end}


def _smoothstep(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def joint_trajectory(
    start: Mapping[str, float], end: Mapping[str, float], duration_s: float, fps: int
) -> list[dict[str, float]]:
    """Eased trajectory from start to end, one pose per control tick; the last pose is exactly `end`."""
    steps = max(1, round(duration_s * fps))
    return [blend_poses(start, end, _smoothstep(i / steps)) for i in range(1, steps + 1)]


def _with_gripper(pose: Mapping[str, float], value: float) -> dict[str, float]:
    return {**pose, GRIPPER_KEY: value}


def grasp_waypoints(
    home: Mapping[str, float],
    hover: Mapping[str, float],
    grasp: Mapping[str, float],
    gripper_closed: float,
    release: bool = False,
) -> list[Waypoint]:
    """home -> hover (open) -> descend -> close -> lift -> [place -> release -> retreat] -> home."""
    open_grip = grasp[GRIPPER_KEY]
    waypoints = [
        Waypoint("hover", dict(hover), 2.0),
        Waypoint("descend", dict(grasp), 1.5),
        Waypoint("close", _with_gripper(grasp, gripper_closed), 1.0),
        Waypoint("lift", _with_gripper(hover, gripper_closed), 1.5),
    ]
    if release:
        waypoints += [
            Waypoint("place", _with_gripper(grasp, gripper_closed), 1.5),
            Waypoint("release", _with_gripper(grasp, open_grip), 0.8),
            Waypoint("retreat", _with_gripper(hover, open_grip), 1.2),
            Waypoint("home", dict(home), 2.0),
        ]
    else:
        waypoints.append(Waypoint("home", _with_gripper(home, gripper_closed), 2.0))
    return waypoints
