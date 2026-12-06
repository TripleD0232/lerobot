"""Tests of the all-object navigation (nav_object.py, arena.TARGETS): stop regions, the heading gate, the wall-foot
line, one privileged episode to an object to be grasped.

python -m pytest examples/lekiwi/paraflex_sim/tests/test_nav_object.py -q
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arena import TARGETS, reference_point  # noqa: E402
from nav_object import YawGate, wall_heading  # noqa: E402
from paraflex_config import ASSETS  # noqa: E402

needs_assets = pytest.mark.skipif(
    not (ASSETS / "generated" / "manifest.json").exists(), reason="run export_usd.py first"
)


def test_every_aim_lies_in_its_success_region():
    for oid, t in TARGETS.items():
        lo, hi = t["region"]["forward"]
        assert lo <= t["aim"] <= hi, oid
        rlo, rhi = t["region"]["right"]
        assert rlo <= 0.0 <= rhi, oid
        assert t["standoff"] > t["aim"] + 0.1, oid


def test_reference_point_turns_the_grasp_offset_with_the_object():
    # the phillips screwdriver grasps 0.045 m along its local +y; turned 90 deg CCW that is world -x
    assert reference_point("phillips_screwdriver", (1.0, 2.0), 90.0) == pytest.approx([0.955, 2.0])
    # containers: the footprint middle
    assert reference_point("green_box", (1.0, 2.0), 0.0, (1.1, 2.0)) == pytest.approx([1.1, 2.0])


def test_wall_heading_faces_the_wall():
    # robot heading 0 faces +y: the north wall (inward normal -y) is straight ahead
    assert wall_heading((0.0, -1.0)) == pytest.approx(0.0)
    assert wall_heading((1.0, 0.0)) == pytest.approx(math.pi / 2)  # west wall: turn CCW to face -x
    assert wall_heading((-1.0, 0.0)) == pytest.approx(-math.pi / 2)


def test_yaw_gate_drops_a_flip_and_relocks_on_a_lasting_change():
    g = YawGate(max_jump=30.0, relock=5)
    assert g(5.0) == 5.0
    assert g(85.0) == 5.0  # a 90 deg flip of a box edge: held
    assert g(7.0) == 7.0
    g.turn(4.0)  # the robot turned 4 deg CCW: 3 deg left to turn
    assert g(None) == pytest.approx(3.0)
    for _ in range(4):
        assert g(60.0) == pytest.approx(3.0)
    assert g(60.0) == 60.0  # five frames in a row: a real change


@pytest.fixture(scope="module")
def sim():
    from paraflex_env import ParaFlexLeKiwiSim  # noqa: PLC0415

    with ParaFlexLeKiwiSim("arena_final.yaml", cameras=("front",)) as s:
        yield s


@needs_assets
def test_wall_line_from_the_arena_centre(sim):
    import mujoco  # noqa: PLC0415
    from arena import sample_arena_layout  # noqa: PLC0415
    from nav_box import TRAVEL_POSE, FrontCamera  # noqa: PLC0415
    from nav_object import Segmenter, wall_lines  # noqa: PLC0415
    from paraflex_config import dataset_to_sim_deg  # noqa: PLC0415

    cam = FrontCamera(sim)
    layout = sample_arena_layout(sim, np.random.default_rng(0))
    sim.reset(layout=layout["objects"], robot_pose=layout["robot"], settle_s=0.2)
    jaw = float(sim.data.qpos[sim._jaw_qadr])
    seg = Segmenter(sim)
    for n in ((0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)):
        for a in (-12.0, 0.0, 12.0):  # the turn that would square the robot up to the wall
            sim.set_base_pose(0.0, 0.0, wall_heading(n) - math.radians(a))
            sim.set_arm_sim(np.radians(dataset_to_sim_deg(np.array(TRAVEL_POSE), "C")), jaw)
            mujoco.mj_forward(sim.model, sim.data)
            lines = wall_lines(cam, sim.render("front"), seg() == Segmenter.BACKGROUND)
            front = min(lines, key=lambda ln: abs(ln["yaw_deg"] - a))
            assert front["yaw_deg"] == pytest.approx(a, abs=1.0), (n, a)
            assert front["distance"] == pytest.approx(0.9, abs=0.02), (n, a)


@needs_assets
def test_privileged_episode_reaches_a_grasp_stop(sim):
    from arena import footprints, sample_arena_layout  # noqa: PLC0415
    from nav_box import FrontCamera  # noqa: PLC0415
    from nav_object import _heights, run_episode  # noqa: PLC0415

    sim._arena_fps = footprints(sim)
    sim._arena_heights = _heights(sim)
    layout = sample_arena_layout(sim, np.random.default_rng(7))
    r = run_episode(sim, FrontCamera(sim), layout, "cutter", "privileged", max_s=40.0)
    assert r["success"], r
    assert abs(r["error_to_aim"][0]) < 0.01 and abs(r["error_to_aim"][1]) < 0.01
