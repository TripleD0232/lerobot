"""Object layouts for the closed arena (configs/arena_*.yaml): every object along a wall, the robot in the middle.

Rules (the user's arena, 2026-12-06: objects against the walls or a short distance from them, the robot moving only in
the middle, so no obstacle avoidance is needed):
  - each object stands at one of the four walls, its long axis parallel to the wall (containers exactly, the others
    within +-15 deg), the gap between its footprint and the wall from background.arena.wall_gap (containers: against
    the wall; the objects to be grasped: a few cm off it);
  - objects keep min_gap between their footprints and corner_margin to the side walls;
  - every object must be reachable: the robot circle (boundary_radius + 2 cm) on the straight line from the stand-off
    (0.55 m in front of the object, along the wall normal) to the stop pose (APPROACH_STOP) touches no other object
    and no wall;
  - the robot starts within robot_start.half_size of the centre, any heading.
Footprints come from the exported collision geometry (assets/generated/manifest.json), in each object's own frame.
"""

from __future__ import annotations

import json
import math

import numpy as np
from paraflex_config import ASSETS

CONTAINERS = ("green_box", "blue_box", "mesh_pen_cup", "white_tin")
# robot centre to the object's footprint centre at the stop (m): containers = the place-ready pose of the Isaac final
# tasks (box centre 0.35 m ahead); the others: [P] until the grasp stop region is fitted from the real grasp episodes
APPROACH_STOP = {"container": 0.35, "other": 0.30}
STANDOFF = 0.55
ROBOT_MARGIN = 0.02


def footprints(sim) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """object id -> (lo, hi) of its collision footprint in its own frame (x, y)."""
    from build_scene import bbox_of  # noqa: PLC0415

    man = json.loads((ASSETS / "generated" / "manifest.json").read_text())
    out = {}
    for oid, o in sim.cfg["objects"].items():
        mo = man["objects"].get(o.get("usd"))
        if mo is None:
            continue
        geoms = [g for b in mo["bodies"] for g in b["geoms"] if g["collision"]] or [
            g for b in mo["bodies"] for g in b["geoms"]
        ]
        lo, hi = bbox_of(geoms)
        out[oid] = (lo[:2], hi[:2])
    return out


def _rect(centre, yaw, half) -> np.ndarray:
    """4 corners of an oriented rectangle."""
    c, s = math.cos(yaw), math.sin(yaw)
    r = np.array([[c, -s], [s, c]])
    return np.array(centre) + (r @ (np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * half).T).T


def _rects_overlap(a: np.ndarray, b: np.ndarray, gap: float) -> bool:
    """Separating-axis test for two convex polygons, b inflated by `gap`."""
    for poly in (a, b):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            pa, pb = a @ n, b @ n
            if pa.max() + gap <= pb.min() or pb.max() + gap <= pa.min():
                return False
    return True


def _circle_hits_rect(c, r, rect: np.ndarray) -> bool:
    """circle (centre c, radius r) against a convex polygon"""

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    sides = [cross(rect[(i + 1) % 4] - rect[i], np.asarray(c) - rect[i]) for i in range(4)]
    inside = all(s >= 0 for s in sides) or all(s <= 0 for s in sides)
    if inside:
        return True
    for i in range(4):
        p, q = rect[i], rect[(i + 1) % 4]
        t = np.clip(np.dot(c - p, q - p) / np.dot(q - p, q - p), 0, 1)
        if np.linalg.norm(c - (p + t * (q - p))) < r:
            return True
    return False


def sample_arena_layout(sim, rng: np.random.Generator, tries: int = 500) -> dict | None:
    """{'objects': {id: (x, y, yaw_deg)}, 'robot': (x, y, yaw_deg), 'walls': {id: (side, normal)}, 'rejects': {...}}"""
    cfg = sim.cfg
    ar = cfg["background"]["arena"]
    (cx, cy), (iw, idp) = ar.get("centre", [0.0, 0.0]), ar["inner_size"]
    gaps = ar.get("wall_gap", {"container": [0.0, 0.01], "other": [0.05, 0.12]})
    corner, min_gap = ar.get("corner_margin", 0.03), ar.get("min_gap", 0.03)
    rs = ar.get("robot_start", {"half_size": 0.25, "yaw_deg": [-180.0, 180.0]})
    robot_r = cfg["robot"].get("boundary_radius", 0.19) + ROBOT_MARGIN
    fps = footprints(sim)
    if not hasattr(sim, "_arena_fps"):
        sim._arena_fps = fps
    # walls: inward normal n, tangent t, inner-face offset along n from the centre, length along t
    walls = {
        "north": (np.array([0, -1.0]), np.array([1.0, 0]), idp / 2, iw),
        "south": (np.array([0, 1.0]), np.array([1.0, 0]), idp / 2, iw),
        "east": (np.array([-1.0, 0]), np.array([0, 1.0]), iw / 2, idp),
        "west": (np.array([1.0, 0]), np.array([0, 1.0]), iw / 2, idp),
    }
    centre = np.array([cx, cy])
    rejects: dict[str, int] = {}

    def reject(why):
        rejects[why] = rejects.get(why, 0) + 1

    def inside_walls(p, r):
        return abs(p[0] - cx) <= iw / 2 - r and abs(p[1] - cy) <= idp / 2 - r

    ids = [o for o in cfg["objects"] if o in fps]
    ids.sort(key=lambda o: (o not in CONTAINERS, rng.random()))  # big containers first
    for _ in range(tries):
        placed: dict[str, tuple] = {}
        ok = True
        for oid in ids:
            lo, hi = fps[oid]
            half, off = (hi - lo) / 2, (hi + lo) / 2
            kind = "container" if oid in CONTAINERS else "other"
            for _ in range(60):
                side = rng.choice(list(walls))
                n, t, d_face, length = walls[side]
                long_x = half[0] >= half[1]
                yaw = math.atan2(t[1], t[0]) + (0.0 if long_x else math.pi / 2)
                yaw += math.pi * int(rng.integers(2))
                if kind == "other":
                    yaw += math.radians(rng.uniform(-15.0, 15.0))
                corners = _rect([0, 0], yaw, half)
                ext_n, ext_t = np.ptp(corners @ n) / 2, np.ptp(corners @ t) / 2
                gap = rng.uniform(*gaps[kind])
                # room at the corner for the object, and for the robot standing in front of it
                along = min(length / 2 - ext_t - corner, length / 2 - robot_r - 0.01)
                if along <= 0:
                    continue
                s = rng.uniform(-along, along)
                rc = centre - n * d_face + n * (gap + ext_n) + t * s  # footprint centre
                rect = _rect(rc, yaw, half)
                if any(_rects_overlap(rect, p[3], min_gap) for p in placed.values()):
                    continue
                c, si = math.cos(yaw), math.sin(yaw)
                origin = rc - np.array([c * off[0] - si * off[1], si * off[0] + c * off[1]])
                placed[oid] = (origin, math.degrees(yaw), side, rect, rc, kind)
                break
            else:
                ok = False
                break
        if not ok:
            reject("no_room")
            continue
        # every object reachable along its wall normal, from the stand-off to the stop
        blocked = None
        for oid, (_, _, side, _, rc, kind) in placed.items():
            n = walls[side][0]
            for d in np.linspace(APPROACH_STOP[kind], STANDOFF, 5):
                p = rc + n * d
                if not inside_walls(p, robot_r):
                    blocked = f"wall_{oid}"
                    break
                hit = [o for o, q in placed.items() if o != oid and _circle_hits_rect(p, robot_r, q[3])]
                if hit:
                    blocked = "corridor"
                    break
            if blocked:
                break
        if blocked:
            reject(blocked if blocked == "corridor" else "corner")
            continue
        half_s = rs.get("half_size", 0.25)
        start = centre + rng.uniform(-half_s, half_s, 2)
        if any(_circle_hits_rect(start, robot_r + 0.05, q[3]) for q in placed.values()):
            reject("start")
            continue
        return {
            "objects": {o: (float(q[0][0]), float(q[0][1]), float(q[1])) for o, q in placed.items()},
            "robot": (
                float(start[0]),
                float(start[1]),
                float(rng.uniform(*rs.get("yaw_deg", [-180.0, 180.0]))),
            ),
            "walls": {o: (q[2], walls[q[2]][0].tolist()) for o, q in placed.items()},
            "rejects": rejects,
        }
    return None
