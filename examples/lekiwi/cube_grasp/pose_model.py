"""Maps a cube pixel (u, v) in the front camera to arm joint poses, fitted from taught samples.

The front camera and the arm are both fixed to the chassis and the cube sits on the floor, so each
pixel corresponds to one floor position, and so to one hover/grasp pose. A low-order polynomial in
(u, v) per joint captures that mapping without camera intrinsics or inverse kinematics.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ARM_JOINTS = (
    "arm_shoulder_pan.pos",
    "arm_shoulder_lift.pos",
    "arm_elbow_flex.pos",
    "arm_wrist_flex.pos",
    "arm_wrist_roll.pos",
    "arm_gripper.pos",
)
PIXEL_SCALE = 100.0  # keeps polynomial features well conditioned
MIN_POINTS_LINEAR = 3
MIN_POINTS_QUADRATIC = 8


@dataclass(frozen=True)
class TeachSample:
    u: float
    v: float
    hover: dict[str, float]
    grasp: dict[str, float]


def _features(u: float, v: float, degree: int) -> np.ndarray:
    x, y = u / PIXEL_SCALE, v / PIXEL_SCALE
    if degree == 1:
        return np.array([1.0, x, y])
    return np.array([1.0, x, y, x * x, x * y, y * y])


@dataclass(frozen=True)
class PoseModel:
    degree: int
    coeffs: tuple[tuple[str, tuple[float, ...]], ...]

    def predict(self, u: float, v: float) -> dict[str, float]:
        feats = _features(u, v, self.degree)
        return {joint: float(feats @ np.array(c)) for joint, c in self.coeffs}


@dataclass(frozen=True)
class GraspModel:
    hover: PoseModel
    grasp: PoseModel
    gripper_closed: float


def fit_pose_model(
    pixels: Sequence[tuple[float, float]], poses: Sequence[Mapping[str, float]], degree: int | None = None
) -> PoseModel:
    if len(pixels) != len(poses):
        raise ValueError("pixels and poses must have the same length")
    if len(pixels) < MIN_POINTS_LINEAR:
        raise ValueError(f"Need at least {MIN_POINTS_LINEAR} taught samples, got {len(pixels)}")
    if degree is None:
        degree = 2 if len(pixels) >= MIN_POINTS_QUADRATIC else 1
    design = np.stack([_features(u, v, degree) for u, v in pixels])
    coeffs = []
    for joint in ARM_JOINTS:
        target = np.array([p[joint] for p in poses])
        solution, *_ = np.linalg.lstsq(design, target, rcond=None)
        coeffs.append((joint, tuple(float(c) for c in solution)))
    return PoseModel(degree=degree, coeffs=tuple(coeffs))


def fit_grasp_model(samples: Sequence[TeachSample], gripper_closed: float) -> GraspModel:
    pixels = [(s.u, s.v) for s in samples]
    return GraspModel(
        hover=fit_pose_model(pixels, [s.hover for s in samples]),
        grasp=fit_pose_model(pixels, [s.grasp for s in samples]),
        gripper_closed=gripper_closed,
    )


def is_within_taught_area(
    u: float, v: float, samples: Sequence[TeachSample], margin_px: float = 30.0
) -> bool:
    """True if (u, v) lies inside the bounding box of the taught pixels (plus a margin)."""
    us = [s.u for s in samples]
    vs = [s.v for s in samples]
    return (min(us) - margin_px <= u <= max(us) + margin_px) and (
        min(vs) - margin_px <= v <= max(vs) + margin_px
    )


def save_teach_data(path: Path, samples: Sequence[TeachSample], gripper_closed: float | None) -> None:
    payload = {"gripper_closed": gripper_closed, "samples": [asdict(s) for s in samples]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_teach_data(path: Path) -> tuple[list[TeachSample], float | None]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = [
        TeachSample(u=float(s["u"]), v=float(s["v"]), hover=dict(s["hover"]), grasp=dict(s["grasp"]))
        for s in payload["samples"]
    ]
    closed = payload.get("gripper_closed")
    return samples, None if closed is None else float(closed)
