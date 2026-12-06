"""Tests of the box navigation (nav_box.py): geometry, camera model, one privileged episode.

python -m pytest examples/lekiwi/paraflex_sim/tests/test_nav_box.py -q
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nav_box import box_rel_yaw, rect_dist, rel_pose  # noqa: E402
from paraflex_config import ASSETS  # noqa: E402

needs_assets = pytest.mark.skipif(
    not (ASSETS / "generated" / "manifest.json").exists(), reason="run export_usd.py first"
)


def test_rel_pose_robot_frame():
    # robot at the origin facing +y: a box 0.5 m ahead and 0.1 m to the right (+x), turned 10 deg CCW
    fwd, right, yaw = rel_pose((0.0, 0.0, 0.0), (0.1, 0.5), math.radians(10.0))
    assert (fwd, right, yaw) == pytest.approx((0.5, 0.1, 10.0))
    # the same scene turned by 90 deg (robot facing -x)
    fwd, right, yaw = rel_pose((0.0, 0.0, math.pi / 2), (-0.5, 0.1), math.radians(100.0))
    assert (fwd, right, yaw) == pytest.approx((0.5, 0.1, 10.0))


def test_box_rel_yaw_is_symmetric_under_half_turns():
    assert box_rel_yaw(170.0) == pytest.approx(-10.0)
    assert box_rel_yaw(-175.0) == pytest.approx(5.0)
    assert box_rel_yaw(30.0) == pytest.approx(30.0)


def test_rect_dist():
    half = (0.115, 0.08)
    assert rect_dist((0.0, 0.0), (0.0, 0.35), 0.0, half) == pytest.approx(0.27)
    assert rect_dist((0.0, 0.35), (0.0, 0.35), 0.3, half) == 0.0


@pytest.fixture(scope="module")
def sim():
    from paraflex_env import ParaFlexLeKiwiSim  # noqa: PLC0415

    with ParaFlexLeKiwiSim("scene_final.yaml", cameras=("front",)) as s:
        yield s


@needs_assets
def test_front_camera_projection_round_trip(sim):
    from nav_box import FrontCamera  # noqa: PLC0415

    cam = FrontCamera(sim)
    for right, fwd in ((0.0, 0.6), (0.2, 0.9), (-0.3, 1.5)):
        p = np.array([[right, fwd, -cam.root_z]])  # a floor point in the base frame
        u, v = cam.project(p)[0]
        assert 0 <= u <= cam.w and 0 <= v <= cam.h
        assert cam.floor_point(u, v) == pytest.approx([right, fwd], abs=1e-6)


@needs_assets
def test_privileged_episode_reaches_the_place_ready_pose(sim):
    from nav_box import FrontCamera, run_episode, sample_layout  # noqa: PLC0415

    layout = sample_layout(sim, np.random.default_rng(3), "green_box")
    r = run_episode(sim, FrontCamera(sim), layout, "green_box", "privileged", max_s=40.0)
    assert r["success"], r
    assert (
        abs(r["error_to_aim"][0]) < 0.01
        and abs(r["error_to_aim"][1]) < 0.01
        and abs(r["error_to_aim"][2]) < 2.0
    )
