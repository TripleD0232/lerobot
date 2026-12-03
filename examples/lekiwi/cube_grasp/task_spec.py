"""The multi-color "grab the <color> cube" task: scene layouts, instructions, and data-diversity helpers.

Task: red, green and blue cubes are always on the floor in front of LeKiwi; the instruction names one
color and the arm must pick that cube up. To make the policy actually *read* the instruction:
  - every layout is recorded once per color (same scene, different target),
  - all cubes are visible in the front camera at the start, and colors never correlate with position,
  - instructions are phrased several ways (CLIP sees more than one sentence pattern).
Recovery and timing diversity:
  - smooth (Ornstein-Uhlenbeck) noise is added to the *executed* arm commands while the dataset keeps
    the clean scripted command (DART), so the policy sees off-nominal states and how to get back,
  - each motion segment's duration is randomly scaled.

Pure functions only; the simulator-dependent parts live in sim_scene.py / auto_record.py.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scripted_policy import sample_cube_placement

COLORS = ("red", "green", "blue")
INSTRUCTION_TEMPLATES = (
    "Grab the {color} cube",
    "Pick up the {color} cube",
    "Grasp the {color} block",
    "Lift the {color} cube",
)
MIN_CUBE_SPACING_M = 0.08  # leaves room for the open jaw between cubes
MAX_LAYOUT_TRIES = 200
CUBE_TRIES_PER_LAYOUT = 30


def _check_color(color: str) -> None:
    if color not in COLORS:
        raise ValueError(f"Unknown color {color!r}; expected one of {COLORS}")


def canonical_instruction(color: str) -> str:
    """The instruction used for evaluation."""
    _check_color(color)
    return INSTRUCTION_TEMPLATES[0].format(color=color)


def sample_instruction(color: str, rng: np.random.Generator) -> str:
    _check_color(color)
    return INSTRUCTION_TEMPLATES[int(rng.integers(len(INSTRUCTION_TEMPLATES)))].format(color=color)


# ------------------------------------------------------------------ scene layout
@dataclass(frozen=True)
class SceneLayout:
    cubes: tuple[tuple[str, float, float, float], ...]  # (color, x, y, yaw) in the robot's frame

    @property
    def colors(self) -> tuple[str, ...]:
        return tuple(c for c, *_ in self.cubes)

    def pose(self, color: str) -> tuple[float, float, float]:
        for c, x, y, yaw in self.cubes:
            if c == color:
                return (x, y, yaw)
        raise KeyError(color)

    def as_cube_poses(self) -> dict[str, tuple[float, float, float]]:
        """Poses keyed by MuJoCo body name, as SyncLeKiwiSim.reset expects."""
        return {f"{c}_cube": (x, y, yaw) for c, x, y, yaw in self.cubes}


def sample_layout(
    rng: np.random.Generator,
    is_visible: Callable[[float, float], bool],
    max_tries: int = MAX_LAYOUT_TRIES,
) -> SceneLayout:
    """Random poses for all COLORS: reachable, spaced apart, and `is_visible(x, y)` for each cube.

    Cubes are placed one by one; if one finds no free spot the whole layout is redrawn.
    """
    for _ in range(max_tries):
        layout = _try_layout(rng, is_visible)
        if layout is not None:
            return layout
    raise RuntimeError(f"Could not place {len(COLORS)} cubes after {max_tries} layout attempts")


def _try_layout(rng: np.random.Generator, is_visible: Callable[[float, float], bool]) -> SceneLayout | None:
    order = [COLORS[i] for i in rng.permutation(len(COLORS))]  # no color gets the "first pick" bias
    placed: list[tuple[str, float, float, float]] = []
    for color in order:
        for _ in range(CUBE_TRIES_PER_LAYOUT):
            p = sample_cube_placement(rng)
            spaced = all(np.hypot(p.x - x, p.y - y) >= MIN_CUBE_SPACING_M for _, x, y, _ in placed)
            if spaced and is_visible(p.x, p.y):
                placed.append((color, p.x, p.y, p.yaw))
                break
        else:
            return None
    return SceneLayout(tuple(sorted(placed, key=lambda c: COLORS.index(c[0]))))


def episode_targets(rng: np.random.Generator) -> list[str]:
    """Each color once, in random order: one layout -> len(COLORS) episodes."""
    return [COLORS[i] for i in rng.permutation(len(COLORS))]


# ------------------------------------------------------------------ camera
def project_point(
    point: np.ndarray, cam_pos: np.ndarray, cam_mat: np.ndarray, fovy_deg: float, width: int, height: int
) -> tuple[float, float] | None:
    """Pixel (u, v) of a world point in a MuJoCo camera (columns of cam_mat: right, up, backward)."""
    local = np.asarray(cam_mat).T @ (np.asarray(point, dtype=float) - np.asarray(cam_pos, dtype=float))
    depth = -local[2]
    if depth <= 1e-6:
        return None
    focal = (height / 2) / np.tan(np.radians(fovy_deg) / 2)
    return (width / 2 + focal * local[0] / depth, height / 2 - focal * local[1] / depth)


# ------------------------------------------------------------------ action noise and timing
def smooth_noise(
    rng: np.random.Generator, steps: int, dims: int, sigma: float, tau_steps: float
) -> np.ndarray:
    """Ornstein-Uhlenbeck noise, stationary std `sigma`, correlation time `tau_steps` ticks."""
    decay = np.exp(-1.0 / tau_steps)
    kick = sigma * np.sqrt(1.0 - decay**2)
    noise = np.empty((steps, dims))
    current = rng.normal(0.0, sigma, dims)
    for t in range(steps):
        current = decay * current + kick * rng.normal(0.0, 1.0, dims)
        noise[t] = current
    return noise


def perturb_actions(
    actions: Sequence[Mapping[str, float]], noise: np.ndarray, keys: Sequence[str]
) -> list[dict[str, float]]:
    """New action dicts with noise[t, i] added to keys[i]; other keys copied unchanged."""
    if noise.shape != (len(actions), len(keys)):
        raise ValueError(f"noise shape {noise.shape} != ({len(actions)}, {len(keys)})")
    return [
        {**action, **{k: float(action[k] + noise[t, i]) for i, k in enumerate(keys)}}
        for t, action in enumerate(actions)
    ]


def sample_time_scales(rng: np.random.Generator, count: int, low: float, high: float) -> list[float]:
    return [float(s) for s in rng.uniform(low, high, count)]


def boxes_overlap(a: Sequence[float], b: Sequence[float], margin: float) -> bool:
    """Whether two pixel boxes (u0, v0, u1, v1), each grown by `margin`, intersect."""
    return not (a[2] + margin < b[0] or b[2] + margin < a[0] or a[3] + margin < b[1] or b[3] + margin < a[1])


# ------------------------------------------------------------------ scoring
OUTCOMES = ("success", "wrong_cube", "timeout")


def classify_outcome(
    lifts: Mapping[str, float], target: str, min_lift_m: float, other_max_m: float
) -> str | None:
    """'success' if only the target is lifted, 'wrong_cube' if another one is, None while undecided."""
    if any(lift >= other_max_m for color, lift in lifts.items() if color != target):
        return "wrong_cube"
    if lifts[target] >= min_lift_m:
        return "success"
    return None


def summarize_outcomes(results: Sequence[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """Counts per target color (and 'all') of each outcome, from (target, outcome) pairs."""
    summary: dict[str, dict[str, int]] = {}
    for group in [*sorted({t for t, _ in results}), "all"]:
        picked = [o for t, o in results if group in ("all", t)]
        summary[group] = {"episodes": len(picked), **{o: picked.count(o) for o in OUTCOMES}}
    return summary
