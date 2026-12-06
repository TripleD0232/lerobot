"""Drive to any object of the closed arena (configs/arena_final.yaml): containers to their place-ready pose, the
objects to be grasped to where the real robot grasped them.

    python examples/lekiwi/paraflex_sim/nav_object.py --mode privileged --episodes 10            # all 10 objects
    python examples/lekiwi/paraflex_sim/nav_object.py --mode privileged --targets cutter marker_red --view

The stop of each object comes from arena.TARGETS (one source for the layout sampler, the controller and the judge):
a reference point (the container centre, or the grasp point of the object to be grasped) straight ahead of the robot
at `aim`, the robot facing the wall the object stands at. Success: containers inside the Isaac place-ready region;
graspables with the true grasp point inside the p10..p90 of the real grasps of jjjff/lekiwi-all (either M5 screw
counts: a real detector cannot tell them apart); no robot contact; the arm unfolded back to rest at the end.

Modes: privileged = the controller gets the true reference point and the wall heading while the point is in the front
image (else it searches); oracle = the front camera, with MuJoCo's segmentation as a perfect class detector (no part
ids, the configs' seen_at_reset pixel floors): OracleEstimator for the position, the foot of the wall behind the
target for the heading (YawGate drops flips).
Each episode folds the arm into nav_box.TRAVEL_POSE, drives (search, approach to the target's stand-off, straight in on
odometry), and unfolds back to rest, as nav_box.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from arena import TARGETS, footprints, reference_point, sample_arena_layout
from nav_box import (
    ARM_KEYS_DS,
    ARM_RAMP_S,
    FPS,
    TRAVEL_POSE,
    BoxEstimator,
    Controller,
    FrontCamera,
    box_rel_yaw,
    rect_dist,
    rel_pose,
    robot_contacts,
    wrap_deg,
    yaw_of_quat,
)
from paraflex_env import ParaFlexLeKiwiSim

CONFIG = "arena_final.yaml"
ROBOT_RADIUS = 0.19
ROBOT_GAP = 0.03  # Isaac robot_frame robot_gap (containers)


def object_centre(sim: ParaFlexLeKiwiSim, oid: str) -> np.ndarray:
    """World xy of the middle of the object's footprint now (it may have been pushed)."""
    pos, quat = sim.object_pose(oid)
    yaw = yaw_of_quat(quat)
    lo, hi = sim._arena_fps[oid]
    off = (lo + hi) / 2
    return pos[:2] + np.array(
        [math.cos(yaw) * off[0] - math.sin(yaw) * off[1], math.sin(yaw) * off[0] + math.cos(yaw) * off[1]]
    )


def object_ref(sim: ParaFlexLeKiwiSim, oid: str) -> np.ndarray:
    """World xy of the object's reference point now: its grasp point, or the footprint middle (containers)."""
    pos, quat = sim.object_pose(oid)
    return reference_point(oid, pos[:2], math.degrees(yaw_of_quat(quat)), object_centre(sim, oid))


def wall_heading(normal) -> float:
    """Robot heading (rad; 0 = facing +y) that faces the wall whose inward normal is `normal`."""
    return math.atan2(normal[0], -normal[1])


def outline_inside(cam: FrontCamera, sim: ParaFlexLeKiwiSim, oid: str) -> float:
    """Share of the object's footprint box (12 edges at its height) that projects inside the front image."""
    pos, quat = sim.object_pose(oid)
    yaw = yaw_of_quat(quat)
    lo, hi = sim._arena_fps[oid]
    h = sim._arena_heights[oid]
    x, y, th = sim.base_pose
    pts = []
    for sx in (lo[0], hi[0]):
        for sy in (lo[1], hi[1]):
            for z in (0.0, h):
                wx = pos[0] + math.cos(yaw) * sx - math.sin(yaw) * sy
                wy = pos[1] + math.sin(yaw) * sx + math.cos(yaw) * sy
                fwd, right, _ = rel_pose((x, y, th), (wx, wy), 0.0)
                pts.append([right, fwd, z - cam.root_z])
    c = np.array(pts)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
    p = np.concatenate([c[i] + np.linspace(0, 1, 20)[:, None] * (c[j] - c[i]) for i, j in edges])
    pc = (p - cam.t_bc) @ cam.r_bc
    front = pc[:, 2] < -1e-3
    u = cam.w / 2 + cam.f * pc[:, 0] / np.where(front, -pc[:, 2], 1)
    v = cam.h / 2 - cam.f * pc[:, 1] / np.where(front, -pc[:, 2], 1)
    return float((front & (u >= 0) & (u <= cam.w) & (v >= 0) & (v <= cam.h)).mean())


def wall_lines(
    cam: FrontCamera, rgb: np.ndarray, valid: np.ndarray | None = None, v_dark: int = 45, max_lines: int = 2
) -> list[dict]:
    """The foot of the black arena walls in the front image, as lines on the floor (robot frame: x right, y forward).
    Per image column the lowest dark-to-floor edge (a dark run of >= 6 px above a non-dark pixel), back-projected onto
    the floor; then up to `max_lines` RANSAC lines (two at a corner). Each: point, unit direction, inliers, length,
    distance from the robot centre, and `yaw_deg`: the turn (+ = CCW) that would square the robot up to that wall."""
    dark = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2] < v_dark
    h, w = dark.shape
    pts = []
    for u in range(2, w - 2, 3):
        col = dark[:, u]
        edges = np.nonzero(col[:-1] & ~col[1:])[0]  # dark at r, floor at r + 1
        for r in edges[::-1]:
            ok = valid is None or (valid[min(r + 3, h - 1), u] and valid[r - 5 : r + 1, u].all())
            if r >= 6 and col[r - 5 : r + 1].all() and ok:  # neither side may be an object (a dark marker)
                p = cam.floor_point(u + 0.5, r + 1.0)
                if p is not None and np.hypot(*p) < 3.0:
                    pts.append(p)
                break
    pts = np.array(pts)
    rng = np.random.default_rng(0)
    lines = []
    while len(pts) >= 12 and len(lines) < max_lines:
        best = None
        for _ in range(80):
            i, j = rng.choice(len(pts), 2, replace=False)
            d = pts[j] - pts[i]
            n = np.linalg.norm(d)
            if n < 0.05:
                continue
            d /= n
            inl = np.abs((pts - pts[i]) @ np.array([-d[1], d[0]])) < 0.01
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 12:
            break
        q = pts[best]
        c = q.mean(0)
        d = np.linalg.svd(q - c)[2][0]
        normal = np.array([-d[1], d[0]])
        dist = abs(float(c @ normal))
        yaw = math.degrees(math.atan2(d[1], d[0]))
        yaw = (yaw + 90.0) % 180.0 - 90.0  # the line has no direction
        lines.append(
            {
                "point": c,
                "dir": d,
                "inliers": int(best.sum()),
                "length": float(np.ptp((q - c) @ d)),
                "distance": dist,
                "yaw_deg": yaw,
            }
        )
        pts = pts[~best]
    return lines


def floor_points(cam: FrontCamera, u: np.ndarray, v: np.ndarray, height: float = 0.0) -> np.ndarray:
    """Vectorised FrontCamera.floor_point: (N,) pixels -> (M, 2) base-frame (right, forward) on the plane `height`."""
    d = np.stack([(u - cam.w / 2) / cam.f, -(v - cam.h / 2) / cam.f, -np.ones_like(u, float)], 1) @ cam.r_bc.T
    d = d[d[:, 2] < -1e-6]
    s = (cam.t_bc[2] - (height - cam.root_z)) / -d[:, 2]
    return (cam.t_bc + s[:, None] * d)[:, :2]


class Segmenter:
    """Per pixel of the front image: the index of the object (into `names`), ROBOT, or BACKGROUND (floor, walls).
    The stand-in for a trained detector: class masks, no part ids."""

    ROBOT, BACKGROUND = -2, -1

    def __init__(self, sim: ParaFlexLeKiwiSim):
        m = sim.model
        if not hasattr(sim, "_robot_bodies"):
            robot_contacts(sim)
        self.sim, self.names = sim, list(sim.cfg["objects"])
        lab = np.full(m.ngeom + 1, self.BACKGROUND, np.int32)  # the last entry: no geom
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b in sim._robot_bodies:
                lab[g] = self.ROBOT
            elif (root := sim._root_name(b)) in self.names:
                lab[g] = self.names.index(root)
        self.lab = lab

    def __call__(self) -> np.ndarray:
        seg = self.sim.segment("front")
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        out = self.lab[geom]
        out[seg[..., 1] == int(mujoco.mjtObj.mjOBJ_SKIN)] = self.ROBOT  # the fins
        return out


class MaskBoxEstimator(BoxEstimator):
    """nav_box.BoxEstimator (silhouette fit + bottom-edge yaw) on a given mask and footprint, long side first."""

    def __init__(self, cam: FrontCamera, size: np.ndarray, self_mask: np.ndarray):
        super().__init__(cam, "mask", self_mask)
        self.box_size = np.array(size, float)
        self.frame_mask: np.ndarray | None = None

    def mask_full(self, rgb: np.ndarray) -> np.ndarray:
        return self.frame_mask


class YawGate:
    """Rejects heading jumps (90 deg flips of a box edge, a wrong wall at a corner): a candidate more than `max_jump`
    from the held value is used only after `relock` frames in a row. The held value follows the robot's own turn."""

    def __init__(self, max_jump: float = 30.0, relock: int = 5):
        self.max_jump, self.relock = max_jump, relock
        self.held: float | None = None
        self.pending = 0
        self.rejected = 0

    def turn(self, dtheta_deg: float) -> None:
        if self.held is not None:
            self.held -= dtheta_deg

    def __call__(self, psi: float | None) -> float | None:
        if psi is None:
            return self.held
        if self.held is None or abs(wrap_deg(psi - self.held)) <= self.max_jump:
            self.held, self.pending = psi, 0
            return psi
        self.pending += 1
        self.rejected += 1
        if self.pending >= self.relock:
            self.held, self.pending = psi, 0
        return self.held


class OracleEstimator:
    """Target position from its class mask; heading from the arena wall behind it.
    - containers: the silhouette fit of nav_box (footprint of the class), centre = the reference point;
    - graspables: the mask pixels back-projected to half the class height, their mean (no part ids, so this is the
      object's middle, not its grasp point); M5 screws: either one, the blob nearest the last estimate;
    - heading: the wall-foot line nearest the target (wall_lines on pixels that are not robot or object), else the
      container's own edge yaw; both through YawGate; a container yaw > 30 deg off the wall is a flip and dropped."""

    def __init__(self, cam: FrontCamera, seg: Segmenter, oid: str, size: np.ndarray, self_mask: np.ndarray):
        self.cam, self.spec = cam, TARGETS[oid]
        cat = self.spec["category"]
        same = [
            o for o in seg.names if o == oid or (cat == "screw" and TARGETS.get(o, {}).get("category") == cat)
        ]
        self.ids = [seg.names.index(o) for o in same]
        self.size = np.array(size, float)  # footprint long side, short side, height
        self.box = MaskBoxEstimator(cam, self.size, self_mask) if cat == "container" else None
        self.gate = YawGate()
        self.last: np.ndarray | None = None  # (right, forward) of the last estimate
        self.line: dict | None = None

    def _blob(self, mask: np.ndarray) -> np.ndarray:
        """One instance: the blob (pieces within 3 px joined) nearest the last estimate, else the largest. Picks one of
        the two M5 screws, and drops stray pixels of the class far from the object (a detector gives instances)."""
        n, comp, stats, _ = cv2.connectedComponentsWithStats(
            cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)), connectivity=8
        )
        if n <= 2:
            return mask
        best, key = None, None
        for k in range(1, n):
            part = mask & (comp == k)
            ys, xs = np.nonzero(part)
            if not len(xs):
                continue
            pts = floor_points(self.cam, xs + 0.5, ys + 0.5, self.size[2] / 2)
            if not len(pts):
                continue
            score = np.linalg.norm(pts.mean(0) - self.last) if self.last is not None else -len(xs)
            if key is None or score < key:
                best, key = part, score
        return best if best is not None else mask

    def __call__(self, rgb: np.ndarray, lab: np.ndarray, dtheta_deg: float) -> dict | None:
        self.gate.turn(dtheta_deg)
        mask = np.isin(lab, self.ids)
        if mask.sum() < self.spec["min_px"]:
            if self.box is not None:
                self.box.last = None
            return None
        mask = self._blob(mask)
        if mask.sum() < self.spec["min_px"]:  # the instance itself, not scattered pixels of the class
            return None
        psi_obj = None
        if self.box is not None:
            # a detector's mask is solid; the render of the wire-mesh tin is a lattice the wall shows through
            hull = cv2.convexHull(np.argwhere(mask)[:, ::-1].astype(np.int32))
            mask = cv2.fillConvexPoly(np.zeros(mask.shape, np.uint8), hull, 1).astype(bool)
            self.box.frame_mask = mask
            b = self.box(rgb, min_px=1)
            if b is None:
                return None
            fwd, right, psi_obj = b["forward"], b["right"], b["yaw_deg"]
        else:
            ys, xs = np.nonzero(mask)
            pts = floor_points(self.cam, xs + 0.5, ys + 0.5, self.size[2] / 2)
            if not len(pts):
                return None
            right, fwd = pts.mean(0)
        self.last = np.array([right, fwd])
        self.line = None
        for ln in wall_lines(self.cam, rgb, lab == Segmenter.BACKGROUND):
            off = abs(float(np.cross(self.last - ln["point"], ln["dir"])))
            nrm = np.array([-ln["dir"][1], ln["dir"][0]])
            nrm = nrm if ln["point"] @ nrm > 0 else -nrm  # away from the robot
            behind = ln["point"] @ nrm > self.last @ nrm - 0.02  # the target's wall is behind the target
            if off < 0.35 and behind and (self.line is None or off < self.line["offset"]):
                self.line = {**ln, "offset": off}
        psi_wall = self.line["yaw_deg"] if self.line else None
        src = "wall" if psi_wall is not None else None
        if psi_wall is not None and psi_obj is not None and abs(box_rel_yaw(psi_obj - psi_wall)) > 30.0:
            psi_obj = None  # a flipped box edge
        cand = psi_wall if psi_wall is not None else psi_obj
        if src is None and psi_obj is not None:
            src = "object"
        psi = self.gate(cand)
        if psi is None:
            psi, src = 0.0, "none"
        elif cand is None or psi != cand:
            src = "held"
        return {
            "forward": float(fwd),
            "right": float(right),
            "yaw_deg": float(psi),
            "px": int(mask.sum()),
            "yaw_from": src,
            "mask": mask,
        }


def class_size(sim: ParaFlexLeKiwiSim, oid: str) -> np.ndarray:
    """Footprint long side, short side and height of the object (a class prior of a detector)."""
    lo, hi = sim._arena_fps[oid]
    ext = np.sort(hi - lo)[::-1]
    return np.array([ext[0], ext[1], sim._arena_heights[oid]])


def ref_in_image(cam: FrontCamera, fwd: float, right: float) -> bool:
    px = cam.project(np.array([[right, fwd, -cam.root_z + 0.005]]))
    return px is not None and 0 <= px[0, 0] <= cam.w and 0 <= px[0, 1] <= cam.h


def judge(sim: ParaFlexLeKiwiSim, cam: FrontCamera, layout: dict, oid: str) -> dict:
    t = TARGETS[oid]
    x, y, th = sim.base_pose
    side, normal = layout["walls"][oid]
    yaw_err = wrap_deg(
        math.degrees(wall_heading(normal) - th)
    )  # + = the robot should turn CCW to face the wall
    cands = (
        [o for o in TARGETS if TARGETS[o]["category"] == t["category"] and o in layout["objects"]]
        if t["category"] == "screw"
        else [oid]
    )
    best = None
    for o in cands:  # either M5 screw counts
        fwd, right, _ = rel_pose((x, y, th), object_ref(sim, o), 0.0)
        reg = t["region"]
        ok = reg["forward"][0] <= fwd <= reg["forward"][1] and reg["right"][0] <= right <= reg["right"][1]
        if t["category"] == "container":
            pos, quat = sim.object_pose(o)
            lo, hi = sim._arena_fps[o]
            ok = ok and reg["yaw_deg"][0] <= yaw_err <= reg["yaw_deg"][1]
            ok = (
                ok
                and rect_dist((x, y), object_ref(sim, o), yaw_of_quat(quat), (hi - lo) / 2)
                >= ROBOT_RADIUS + ROBOT_GAP
            )
            ok = ok and outline_inside(cam, sim, o) >= 0.5
        mf, mr, _ = rel_pose((x, y, th), object_centre(sim, o), 0.0)
        middle_ok = reg["forward"][0] <= mf <= reg["forward"][1] and reg["right"][0] <= mr <= reg["right"][1]
        r = {
            "object": o,
            "forward": fwd,
            "right": right,
            "yaw_deg": yaw_err,
            "in_region": bool(ok),
            "middle_in_region": bool(middle_ok),
        }
        if best is None or (r["in_region"] and not best["in_region"]):
            best = r
    return best


def run_episode(
    sim, cam, layout, oid, mode, max_s, video=None, view=False, odo_error=0.0, overview=False
) -> dict:
    t0 = time.time()
    sim.reset(layout=layout["objects"], robot_pose=layout["robot"], settle_s=0.2)
    rest = sim.state_vector()[:5].copy()
    spec = TARGETS[oid]
    if mode == "oracle":
        ctrl = Controller(alpha=0.4, stable_frames=6, goal_forward=spec["aim"], standoff=spec["standoff"])
        if not hasattr(sim, "_segmenter"):
            sim._segmenter = Segmenter(sim)
        seg = sim._segmenter
    else:
        ctrl = Controller(goal_forward=spec["aim"], standoff=spec["standoff"])
    side, normal = layout["walls"][oid]
    heading = wall_heading(normal)
    state = {"writer": None, "contacts": set(), "steps": 0, "obs": None, "est": None, "estimator": None}
    render = mode == "oracle" or video is not None or view
    errs, at_final, yaw_src = [], None, {}

    def tick(cmd, label):
        obs = sim.step(cmd, render=render)
        if obs is None:
            obs = {
                k: float(v)
                for k, v in zip(("x.vel", "y.vel", "theta.vel"), sim.state_vector()[6:], strict=True)
            }
        state["obs"], state["steps"] = obs, state["steps"] + 1
        state["contacts"] |= robot_contacts(sim) - {"floor"}
        if view:
            if obs.get("front") is not None:
                sim.show_in_viewer({"front": obs["front"]}, width=480)
            if not sim.viewer.is_running():
                raise KeyboardInterrupt
        if video is not None and obs.get("front") is not None:
            img = obs["front"].copy()
            e = state["est"]
            if e is not None:
                cs, _ = cv2.findContours(
                    e["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(img, cs, -1, (255, 0, 255), 2)
                ln = state["estimator"].line
                if ln is not None:
                    ends = np.array([[*(ln["point"] + k * 0.5 * ln["dir"]), -cam.root_z] for k in (-1, 1)])
                    px = cam.project(ends)
                    if px is not None and np.abs(px).max() < 1e4:
                        cv2.line(
                            img, tuple(int(v) for v in px[0]), tuple(int(v) for v in px[1]), (255, 60, 60), 2
                        )
                cv2.putText(
                    img,
                    f"est fwd={e['forward']:.2f} right={e['right']:+.2f} yaw={e['yaw_deg']:+.1f} "
                    f"({e['yaw_from']})",
                    (8, 450),
                    0,
                    0.5,
                    (255, 255, 0),
                    1,
                )
            cv2.putText(
                img, f"{label} {oid} t={state['steps'] / FPS:4.1f}s", (8, 470), 0, 0.5, (255, 255, 0), 1
            )
            if overview and obs.get("overview") is not None:
                top = cv2.resize(
                    obs["overview"], (round(480 * obs["overview"].shape[1] / obs["overview"].shape[0]), 480)
                )
                if state["contacts"]:
                    cv2.putText(
                        top,
                        "CONTACT " + ",".join(sorted(state["contacts"])),
                        (8, 24),
                        0,
                        0.6,
                        (255, 80, 80),
                        2,
                    )
                img = np.hstack([img, top])
            if state["writer"] is None:
                video.parent.mkdir(parents=True, exist_ok=True)
                state["writer"] = cv2.VideoWriter(
                    str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (img.shape[1], img.shape[0])
                )
            state["writer"].write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    def arm_ramp(a, b, label):
        n = round(ARM_RAMP_S * FPS)
        for i in range(n + round(0.2 * FPS)):
            q = a + min(1.0, (i + 1) / n) * (b - a)
            tick(
                {
                    **dict(zip(ARM_KEYS_DS, q.tolist(), strict=True)),
                    "x.vel": 0.0,
                    "y.vel": 0.0,
                    "theta.vel": 0.0,
                },
                label,
            )

    arm_ramp(rest, np.array(TRAVEL_POSE), "FOLD")
    if mode == "oracle":
        state["estimator"] = OracleEstimator(cam, seg, oid, class_size(sim, oid), seg() == Segmenter.ROBOT)
    for _ in range(round(max_s * FPS)):
        x, y, th = sim.base_pose
        fwd, right, _ = rel_pose((x, y, th), object_ref(sim, oid), 0.0)
        psi_true = wrap_deg(math.degrees(heading - th))
        obs = state["obs"]
        odo = np.array([obs["x.vel"], obs["y.vel"], obs["theta.vel"]]) * (1.0 + odo_error)
        est = None
        if mode == "privileged" and ref_in_image(cam, fwd, right):
            est = {"forward": fwd, "right": right, "yaw_deg": psi_true}
        elif mode == "oracle" and ctrl.phase in ("FINAL", "DONE"):
            state["est"] = None  # the blind leg
        elif mode == "oracle":
            est = state["estimator"](obs["front"], seg(), odo[2] / FPS)
            state["est"] = est
            if est is not None:
                yaw_src[est["yaw_from"]] = yaw_src.get(est["yaw_from"], 0) + 1
                if mode == "oracle" and ctrl.phase == "APPROACH" and fwd < 1.0:
                    errs.append(
                        [est["forward"] - fwd, est["right"] - right, wrap_deg(est["yaw_deg"] - psi_true)]
                    )
        phase = ctrl.phase
        cmd = ctrl(est, odo)
        if phase != "FINAL" and ctrl.phase == "FINAL" and ctrl.filt is not None:
            f = ctrl.filt
            at_final = [round(f[0] - fwd, 4), round(f[1] - right, 4), round(wrap_deg(f[2] - psi_true), 2)]
        tick(cmd, ctrl.phase)
        if ctrl.phase == "DONE":
            break
    arm_ramp(np.array(TRAVEL_POSE), rest, "UNFOLD")
    if state["writer"] is not None:
        state["writer"].release()
    j = judge(sim, cam, layout, oid)
    return {
        "target": oid,
        "category": spec["category"],
        "mode": mode,
        "success": bool(j["in_region"] and not state["contacts"] and ctrl.phase == "DONE"),
        "in_region": j["in_region"],
        "done": ctrl.phase == "DONE",
        "contacts": sorted(state["contacts"]),
        "judged_object": j["object"],
        "middle_in_region": j["middle_in_region"],
        "est_error_at_final": at_final,  # filtered estimate - truth when the blind leg starts: fwd m, right m, yaw deg
        "est_mae_near": (
            np.round(np.abs(errs).mean(0), 4).tolist() if errs else None
        ),  # APPROACH, target < 1 m
        "yaw_from": yaw_src,
        "yaw_rejected": state["estimator"].gate.rejected if state["estimator"] else 0,
        "final": {k: round(float(j[k]), 4) for k in ("forward", "right", "yaw_deg")},
        "error_to_aim": [round(j["forward"] - spec["aim"], 4), round(j["right"], 4)],
        "time_s": round(state["steps"] / FPS, 2),
        "wall_s": round(time.time() - t0, 1),
        "wall": side,
        "start": layout["robot"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--mode", choices=("privileged", "oracle"), default="privileged")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    ap.add_argument("--episodes", type=int, default=5, help="Episodes per target.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=45.0)
    ap.add_argument(
        "--odo-error", type=float, default=0.0, help="Scale error of the wheel odometry (e.g. 0.03)."
    )
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--video-dir", type=Path)
    ap.add_argument("--video-overview", action="store_true")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", force=True)
    rng = np.random.default_rng(args.seed)
    cams = ("front", "overview") if args.video_overview else ("front",)
    results = []
    with ParaFlexLeKiwiSim(args.config, cameras=cams, view=args.view) as sim:
        cam = FrontCamera(sim)
        sim._arena_fps = footprints(sim)
        sim._arena_heights = _heights(sim)
        try:
            for oid in args.targets:
                for ep in range(args.episodes):
                    layout = sample_arena_layout(sim, rng)
                    video = args.video_dir / f"{oid}_{ep:02d}.mp4" if args.video_dir else None
                    r = run_episode(
                        sim,
                        cam,
                        layout,
                        oid,
                        args.mode,
                        args.max_seconds,
                        video,
                        args.view,
                        args.odo_error,
                        args.video_overview,
                    )
                    r["episode"] = ep
                    results.append(r)
                    logging.info(
                        "%-22s %02d: %s final %s contacts %s %.1fs",
                        oid,
                        ep,
                        "OK " if r["success"] else "FAIL",
                        r["final"],
                        r["contacts"],
                        r["time_s"],
                    )
        except KeyboardInterrupt:
            logging.info("stopped; %d episodes finished", len(results))
    summary = {}
    for oid in args.targets:
        rs = [r for r in results if r["target"] == oid]
        if rs:
            summary[oid] = {
                "success": f"{sum(r['success'] for r in rs)}/{len(rs)}",
                "in_region": sum(r["in_region"] for r in rs),
                "with_contact": sum(bool(r["contacts"]) for r in rs),
                "median_time_s": float(np.median([r["time_s"] for r in rs])),
                "middle_in_region": sum(r["middle_in_region"] for r in rs),
            }
            fin = [r["est_error_at_final"] for r in rs if r.get("est_error_at_final")]
            if fin:
                summary[oid]["est_error_at_final_median_abs"] = np.round(
                    np.median(np.abs(fin), 0), 4
                ).tolist()
    print(json.dumps({"mode": args.mode, "odo_error": args.odo_error, "summary": summary}, indent=1))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {"mode": args.mode, "odo_error": args.odo_error, "summary": summary, "episodes": results},
                indent=1,
            )
        )


def _heights(sim) -> dict[str, float]:
    """Object heights from the exported collision geometry."""
    import json as _json  # noqa: PLC0415

    from build_scene import bbox_of  # noqa: PLC0415
    from paraflex_config import ASSETS  # noqa: PLC0415

    man = _json.loads((ASSETS / "generated" / "manifest.json").read_text())
    out = {}
    for oid, o in sim.cfg["objects"].items():
        mo = man["objects"].get(o.get("usd"))
        if mo:
            geoms = [g for b in mo["bodies"] for g in b["geoms"] if g["collision"]]
            out[oid] = float(bbox_of(geoms)[1][2])
    return out


if __name__ == "__main__":
    main()
