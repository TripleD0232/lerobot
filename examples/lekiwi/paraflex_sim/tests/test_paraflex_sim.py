"""Tests of the LeKiwi + ParaFlex MuJoCo port. The sim tests need the generated assets (export_usd.py) and skip
without them; nothing here renders.

    python -m pytest examples/lekiwi/paraflex_sim/tests -q
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paraflex_config import (  # noqa: E402
    ASSETS,
    dataset_to_sim_deg,
    gripper_pct_to_opening,
    load_config,
    opening_to_gripper_pct,
    sim_to_dataset_deg,
)
from paraflex_env import ServoModel  # noqa: E402

needs_assets = pytest.mark.skipif(
    not (ASSETS / "generated" / "manifest.json").exists(), reason="run export_usd.py first"
)


# ------------------------------------------------------------------------------------------------ config and units
def test_load_config_merges_bases_and_drops_nulls():
    cfg = load_config("real_grab_cube.yaml")
    assert cfg["task"]["target_id"] == "orange_cube"
    assert "scissors" not in cfg["objects"]  # real_scene.yaml: scissors: ~
    assert cfg["export"]["offset_set"] == "C"
    assert cfg["objects"]["orange_cube"]["random"]["reach"]["r"] == [0.20, 0.46]  # real_grab_cube.yaml wins
    screw = load_config("real_grab_screw_m3x6.yaml")
    assert screw["task"]["target_id"] == "m3x6_screw"
    assert screw["objects"]["orange_cube"]["random"].get("reach") is None


def test_offset_set_c_round_trip_and_rest_pose():
    x = np.random.default_rng(0).uniform(-150, 150, (10, 5))
    assert np.allclose(sim_to_dataset_deg(dataset_to_sim_deg(x)), x)
    # paraflex.yaml: the real rest pose minus set C is robot.arm_start
    rest = [-4.703, -103.78, 96.44, 77.626, 8.835]
    start = np.degrees(load_config("real_grab_cube.yaml")["robot"]["arm_start"][:5])
    assert np.allclose(dataset_to_sim_deg(rest), start, atol=0.02)


def test_gripper_map():
    assert gripper_pct_to_opening(0) == pytest.approx(-0.0017)
    assert gripper_pct_to_opening(100) == pytest.approx(0.025)
    assert opening_to_gripper_pct(gripper_pct_to_opening(42.0)) == pytest.approx(42.0)


def test_servo_model_dead_time_rate_and_cap():
    s = ServoModel(dead_s=0.1, rate_pct_s=100.0, max_pct=96.8, dt=1 / 30)
    s.reset(0.0)
    out = [s(100.0) for _ in range(60)]
    assert out[2] == 0.0  # 3 frames of dead time
    assert out[3] == pytest.approx(100.0 / 30)  # then 100 %/s
    assert max(out) == pytest.approx(96.8)


# ------------------------------------------------------------------------------------------------ sim
@pytest.fixture(scope="module")
def sim():
    from paraflex_env import ParaFlexLeKiwiSim  # noqa: PLC0415

    with ParaFlexLeKiwiSim("real_grab_cube.yaml", cameras=()) as s:
        yield s


@needs_assets
def test_reset_reads_the_real_rest_pose(sim):
    sim.reset(seed=0, layout={sim.target_id: (1.0, 1.0, 0.0)})
    s = sim.state_vector()
    assert np.allclose(s[:5], [-4.703, -103.78, 96.44, 77.626, 8.835], atol=0.1)
    assert s[5] == pytest.approx(2.02, abs=0.3)
    assert np.allclose(s[6:], 0.0, atol=1e-3)


@needs_assets
def test_base_forward_follows_heading_and_reads_back(sim):
    x0, y0, _ = sim.cfg["robot"]["pose"]  # clear of the scene objects (they sit around the world origin)
    sim.reset(seed=0, robot_pose=(x0, y0, 30.0), layout={sim.target_id: (1.0, 1.0, 0.0)})
    for _ in range(30):
        sim.step({"x.vel": 0.05, "y.vel": 0.0, "theta.vel": 0.0}, render=False)
    assert sim.state_vector()[6] == pytest.approx(0.05, abs=0.002)
    for _ in range(15):
        sim.step({"x.vel": 0.0}, render=False)
    x, y, _ = sim.base_pose
    assert math.hypot(x - x0, y - y0) == pytest.approx(0.05, abs=0.003)
    assert math.degrees(math.atan2(y - y0, x - x0)) == pytest.approx(
        120.0, abs=1.0
    )  # forward = +y of the base frame


@needs_assets
def test_arm_follows_command_after_the_delay(sim):
    sim.reset(seed=0, layout={sim.target_id: (1.0, 1.0, 0.0)})
    hold = dict(zip(("arm_shoulder_pan.pos",), (sim.state_vector()[0],), strict=True))
    target = {
        **{
            k: float(v)
            for k, v in zip(
                (
                    "arm_shoulder_pan.pos",
                    "arm_shoulder_lift.pos",
                    "arm_elbow_flex.pos",
                    "arm_wrist_flex.pos",
                    "arm_wrist_roll.pos",
                ),
                sim.state_vector()[:5],
                strict=True,
            )
        },
        **hold,
    }
    target["arm_shoulder_pan.pos"] += 10.0
    for _ in range(4):
        sim.step(target, render=False)
    assert abs(sim.state_vector()[0] - (-4.703)) < 1.0  # still inside the 5-frame delay
    for _ in range(30):
        sim.step(target, render=False)
    assert sim.state_vector()[0] == pytest.approx(-4.703 + 10.0, abs=0.5)
