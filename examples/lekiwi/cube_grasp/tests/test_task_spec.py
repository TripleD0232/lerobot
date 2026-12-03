"""Tests for the multi-color grasp task definition (pure functions, no sim)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task_spec import (  # noqa: E402
    COLORS,
    INSTRUCTION_TEMPLATES,
    MIN_CUBE_SPACING_M,
    SceneLayout,
    canonical_instruction,
    episode_targets,
    perturb_actions,
    project_point,
    sample_instruction,
    sample_layout,
    sample_time_scales,
    smooth_noise,
)


# ------------------------------------------------------------------ instructions
def test_canonical_instruction():
    assert canonical_instruction("red") == "Grab the red cube"


def test_sampled_instructions_mention_the_color_and_vary():
    rng = np.random.default_rng(0)
    texts = {sample_instruction("green", rng) for _ in range(200)}
    assert all("green" in t for t in texts)
    assert len(texts) == len(INSTRUCTION_TEMPLATES)


def test_instruction_rejects_unknown_color():
    with pytest.raises(ValueError):
        canonical_instruction("purple")


# ------------------------------------------------------------------ layout
def test_layout_has_all_cubes_spaced_apart():
    rng = np.random.default_rng(1)
    for _ in range(50):
        layout = sample_layout(rng, is_visible=lambda x, y: True)
        assert set(layout.colors) == set(COLORS)
        pts = [(x, y) for _, x, y, _ in layout.cubes]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                assert np.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) >= MIN_CUBE_SPACING_M


def test_layout_respects_visibility_predicate():
    rng = np.random.default_rng(2)
    layout = sample_layout(rng, is_visible=lambda x, y: y > 0.0)
    assert all(y > 0.0 for _, _, y, _ in layout.cubes)


def test_layout_gives_up_when_impossible():
    with pytest.raises(RuntimeError):
        sample_layout(np.random.default_rng(3), is_visible=lambda x, y: False, max_tries=20)


def test_layout_pose_lookup_and_frozen():
    layout = SceneLayout(cubes=(("red", 0.2, 0.0, 0.1), ("green", 0.25, 0.05, 0.0)))
    assert layout.pose("red") == (0.2, 0.0, 0.1)
    assert layout.as_cube_poses() == {"red_cube": (0.2, 0.0, 0.1), "green_cube": (0.25, 0.05, 0.0)}
    with pytest.raises(AttributeError):
        layout.cubes = ()


def test_episode_targets_cover_each_color_once_per_layout():
    rng = np.random.default_rng(4)
    for _ in range(20):
        targets = episode_targets(rng)
        assert sorted(targets) == sorted(COLORS)


# ------------------------------------------------------------------ camera projection
def test_project_point_center_and_behind():
    # Camera at origin looking along world +x (camera -z), image up = world +z.
    cam_mat = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    u, v = project_point(np.array([1.0, 0.0, 0.0]), np.zeros(3), cam_mat, fovy_deg=60, width=640, height=480)
    assert (u, v) == pytest.approx((320.0, 240.0))
    u_left, _ = project_point(np.array([1.0, 0.2, 0.0]), np.zeros(3), cam_mat, 60, 640, 480)
    assert u_left < 320  # +y (robot left) shows on the image's left
    _, v_up = project_point(np.array([1.0, 0.0, 0.2]), np.zeros(3), cam_mat, 60, 640, 480)
    assert v_up < 240  # higher points are nearer the top of the image
    assert project_point(np.array([-1.0, 0.0, 0.0]), np.zeros(3), cam_mat, 60, 640, 480) is None


# ------------------------------------------------------------------ action noise and timing
def test_smooth_noise_shape_scale_and_reproducible():
    noise = smooth_noise(np.random.default_rng(5), steps=3000, dims=5, sigma=2.0, tau_steps=15)
    assert noise.shape == (3000, 5)
    assert 1.0 < noise.std() < 3.0
    assert np.abs(np.diff(noise, axis=0)).mean() < noise.std() / 2  # smooth, not white
    again = smooth_noise(np.random.default_rng(5), steps=3000, dims=5, sigma=2.0, tau_steps=15)
    assert np.array_equal(noise, again)


def test_perturb_actions_only_touches_listed_keys_and_copies():
    actions = [{"a": 1.0, "b": 2.0, "g": 3.0} for _ in range(4)]
    noise = np.ones((4, 2))
    out = perturb_actions(actions, noise, keys=("a", "b"))
    assert all(o == {"a": 2.0, "b": 3.0, "g": 3.0} for o in out)
    assert actions[0] == {"a": 1.0, "b": 2.0, "g": 3.0}  # inputs untouched


def test_perturb_actions_rejects_bad_noise_shape():
    with pytest.raises(ValueError):
        perturb_actions([{"a": 1.0}], np.zeros((2, 1)), keys=("a",))


def test_time_scales_within_bounds():
    scales = sample_time_scales(np.random.default_rng(6), count=8, low=0.8, high=1.25)
    assert len(scales) == 8
    assert all(0.8 <= s <= 1.25 for s in scales)


def test_boxes_overlap():
    from task_spec import boxes_overlap

    assert boxes_overlap((0, 0, 10, 10), (5, 5, 15, 15), margin=0)
    assert not boxes_overlap((0, 0, 10, 10), (12, 0, 20, 10), margin=0)
    assert boxes_overlap((0, 0, 10, 10), (12, 0, 20, 10), margin=5)  # too close counts as overlapping


def test_classify_outcome():
    from task_spec import classify_outcome

    lifts = {"red": 0.0, "green": 0.0, "blue": 0.0}
    assert classify_outcome({**lifts, "red": 0.06}, "red", min_lift_m=0.04, other_max_m=0.02) == "success"
    assert classify_outcome({**lifts, "blue": 0.06}, "red", 0.04, 0.02) == "wrong_cube"
    assert classify_outcome({**lifts, "red": 0.06, "blue": 0.03}, "red", 0.04, 0.02) == "wrong_cube"
    assert classify_outcome(lifts, "red", 0.04, 0.02) is None  # still undecided


def test_summarize_outcomes():
    from task_spec import summarize_outcomes

    results = [("red", "success"), ("red", "timeout"), ("blue", "wrong_cube"), ("blue", "success")]
    summary = summarize_outcomes(results)
    assert summary["red"] == {"episodes": 2, "success": 1, "wrong_cube": 0, "timeout": 1}
    assert summary["all"]["success"] == 2
    assert summary["all"]["episodes"] == 4
