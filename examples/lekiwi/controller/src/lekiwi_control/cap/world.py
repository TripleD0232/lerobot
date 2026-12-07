"""What the CaP tools see of the world in the dummy and paraflex environments.

- `DummyCapWorld` (environment dummy): a flat 2D world. Objects sit on their seats
  (configs/slots.yaml), moves are exact, a pick holds the item when the guard's geometry says the
  robot stands at it. Mock skills run the timing; this class keeps the state. Tests only.
- `ParaflexCapWorld` (environment paraflex): ground truth from the MuJoCo scene.
- `oracle_detect`: the ground-truth "detector" for both. Objects are projected through the front
  camera model (perception/camera_model.py: field of view, minimum box size), so it misses what a
  real detector would also miss: objects outside the view, and small or far ones. Neither is
  evidence that a real detector works.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from ..perception.camera_model import CameraModel


@dataclass
class WorldObject:
    id: str            # seat name (sim ground truth; logging and the sim verifier only)
    label: str
    category: str
    kind: str          # "item" | "container"
    x: float           # odometry frame (dummy) / robot frame (as returned by objects_in_robot_frame)
    y: float
    state: str = "present"   # item: present | held | placed


class DummyCapWorld:
    """2D stand-in for the dummy environment. Frame = odometry (start pose = origin, +x = start heading)."""

    def __init__(self, slots: Any, start_heading_deg: float = 0.0) -> None:
        self.objects: list[WorldObject] = []
        for s in slots.seats:
            a = math.radians(start_heading_deg + s.heading_deg)
            kind = "container" if s.kind == "home" else "item"
            self.objects.append(WorldObject(s.name, s.label, s.category, kind,
                                            s.distance_m * math.cos(a), s.distance_m * math.sin(a)))
        self.x = self.y = self.yaw = 0.0
        self.held: WorldObject | None = None

    def pose(self) -> tuple[float, float, float]:
        return self.x, self.y, self.yaw

    def drive(self, d: float) -> None:
        self.x += d * math.cos(self.yaw)
        self.y += d * math.sin(self.yaw)

    def turn(self, deg: float) -> None:
        self.yaw = math.atan2(math.sin(self.yaw + math.radians(deg)), math.cos(self.yaw + math.radians(deg)))

    def visible_objects(self) -> list[WorldObject]:
        """Present items and all containers, in the ROBOT frame (x forward, y left)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        out = []
        for o in self.objects:
            if o.kind == "item" and o.state != "present":
                continue
            dx, dy = o.x - self.x, o.y - self.y
            out.append(WorldObject(o.id, o.label, o.category, o.kind, c * dx + s * dy, -s * dx + c * dy, o.state))
        return out

    def find(self, oid: str) -> WorldObject | None:
        return next((o for o in self.objects if o.id == oid), None)

    def pick(self, oid: str) -> bool:
        o = self.find(oid)
        if o is None or o.kind != "item" or o.state != "present" or self.held is not None:
            return False
        o.state, self.held = "held", o
        return True

    def place(self, container_id: str) -> bool:
        c = self.find(container_id)
        if self.held is None or c is None or c.category != self.held.category:
            return False
        self.held.state, self.held = "placed", None
        return True


class ParaflexCapWorld:
    """Ground truth of the paraflex scene for the oracle detector (backends/paraflex.py)."""

    def __init__(self, backend: Any, slots: Any, in_container_m: float = 0.10) -> None:
        self.b = backend
        self.slots = slots
        self.in_container_m = in_container_m
        self.oid = dict(backend.cfg.objects)  # seat -> object id

    def visible_objects(self) -> list[WorldObject]:
        rx, ry, fwd = self.b.robot_pose()
        c, s = math.cos(fwd), math.sin(fwd)
        containers = {seat.category: self.oid.get(seat.name) for seat in self.slots.seats if seat.kind == "home"}
        out = []
        for seat in self.slots.seats:
            oid = self.oid.get(seat.name)
            if oid is None:
                continue
            p = self.b.object_xyz(oid)
            if seat.kind == "item":
                if self.b.held == oid:
                    continue
                cont = containers.get(seat.category)
                if cont is not None:
                    q = self.b.object_xyz(cont)
                    if math.hypot(p[0] - q[0], p[1] - q[1]) <= self.in_container_m:
                        continue  # already sorted: inside its container
            dx, dy = float(p[0]) - rx, float(p[1]) - ry
            out.append(WorldObject(seat.name, seat.label, seat.category,
                                   "container" if seat.kind == "home" else "item", c * dx + s * dy, -s * dx + c * dy))
        return out


def oracle_detect(objects: list[WorldObject], camera: CameraModel, cfg: Any, rng: random.Random) -> list[dict[str, Any]]:
    """Robot-frame objects -> detect_obs() results (see cap/tools.py). `cfg`: core.config.CapOracleConfig."""
    dets = []
    for o in objects:
        dist = math.hypot(o.x, o.y)
        if dist > cfg.max_range_m or o.x <= 0:
            continue
        radius, height = (cfg.container_size if o.kind == "container"
                          else cfg.size_by_category.get(o.category, (0.01, 0.02)))
        box = camera.box_of((o.x, o.y), radius, height)
        if box is None:
            continue
        bearing = math.degrees(math.atan2(o.y, o.x)) + (rng.gauss(0, cfg.bearing_noise_deg) if cfg.bearing_noise_deg else 0.0)
        d = dist + (rng.gauss(0, cfg.distance_noise_m) if cfg.distance_noise_m else 0.0)
        dets.append({"label": o.label, "category": o.category, "kind": o.kind,
                     "bearing_deg": round(bearing, 1), "distance_m": round(d, 3), "conf": 1.0,
                     "box": [round(v, 3) for v in box], "_gt": o.id})
    dets.sort(key=lambda d: d["distance_m"])
    return dets
