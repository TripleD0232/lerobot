"""Color-threshold cube detection on RGB frames."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class HsvRange:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]


# OpenCV HSV: H in [0, 180), S and V in [0, 255]. Red wraps around H=0, hence two ranges.
COLOR_PRESETS: dict[str, tuple[HsvRange, ...]] = {
    "red": (HsvRange((0, 120, 70), (10, 255, 255)), HsvRange((170, 120, 70), (180, 255, 255))),
    "green": (HsvRange((35, 80, 50), (85, 255, 255)),),
    "blue": (HsvRange((95, 120, 50), (130, 255, 255)),),
    "yellow": (HsvRange((20, 120, 100), (35, 255, 255)),),
}


@dataclass(frozen=True)
class Detection:
    u: float  # pixel column of the blob centroid
    v: float  # pixel row of the blob centroid
    area: float
    bbox: tuple[int, int, int, int]  # x, y, w, h


def color_mask(rgb: np.ndarray, ranges: Sequence[HsvRange]) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for r in ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(r.lower), np.array(r.upper)))
    kernel = np.ones((5, 5), dtype=np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def detect_cube(
    rgb: np.ndarray | None, ranges: Sequence[HsvRange], min_area: float = 200.0
) -> Detection | None:
    """Returns the centroid of the largest blob of the given color, or None."""
    if rgb is None or rgb.ndim != 3:
        return None
    contours, _ = cv2.findContours(color_mask(rgb, ranges), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    moments = cv2.moments(largest)
    if area < min_area or moments["m00"] == 0:
        return None
    u = moments["m10"] / moments["m00"]
    v = moments["m01"] / moments["m00"]
    return Detection(
        u=float(u), v=float(v), area=float(area), bbox=tuple(int(x) for x in cv2.boundingRect(largest))
    )


def stable_detection(detections: Sequence[Detection | None], min_hits: int) -> Detection | None:
    """Median detection over a window, or None if the cube was seen in fewer than `min_hits` frames."""
    hits = [d for d in detections if d is not None]
    if len(hits) < min_hits:
        return None
    return Detection(
        u=float(np.median([d.u for d in hits])),
        v=float(np.median([d.v for d in hits])),
        area=float(np.median([d.area for d in hits])),
        bbox=hits[-1].bbox,
    )


def annotate(rgb: np.ndarray, detection: Detection | None, label: str = "") -> np.ndarray:
    """Returns a copy of the frame with the detection drawn on it."""
    out = rgb.copy()
    if detection is None:
        cv2.putText(out, "no cube", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        return out
    x, y, w, h = detection.bbox
    cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 255), 2)
    cv2.drawMarker(out, (round(detection.u), round(detection.v)), (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
    text = f"({detection.u:.0f}, {detection.v:.0f}) {label}"
    cv2.putText(out, text, (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    return out
