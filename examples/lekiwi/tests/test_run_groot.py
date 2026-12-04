"""Tests for run_groot's robot <-> model glue (no robot, GPU or checkpoint needed)."""

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_groot import (  # noqa: E402
    ARM_KEYS,
    STOP_BASE,
    ChunkPlanner,
    hold_action,
    make_config,
    parse_args,
    to_policy_input,
    to_robot_action,
)


def _obs(arm=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)):
    obs = dict(zip(ARM_KEYS, arm, strict=True))
    obs.update({"x.vel": 0.3, "y.vel": -0.1, "theta.vel": 5.0})
    obs["front"] = np.full((480, 640, 3), 255, dtype=np.uint8)
    obs["wrist"] = np.zeros((480, 640, 3), dtype=np.uint8)
    return obs


def test_policy_input_matches_dataset_layout():
    frame = to_policy_input(_obs(), "Grab the cube")
    assert frame["observation.images.front"].shape == (3, 480, 640)
    assert frame["observation.images.front"].max() == 1.0
    assert frame["observation.images.wrist"].max() == 0.0
    # Only the 6 arm values, in the model's order; base velocities are left out.
    assert frame["observation.state"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert frame["task"] == "Grab the cube"


def test_robot_action_keeps_base_stopped():
    action = to_robot_action(np.arange(6, dtype=np.float32))
    assert [action[k] for k in ARM_KEYS] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert {k: action[k] for k in STOP_BASE} == STOP_BASE


def test_robot_action_rejects_wrong_size():
    with pytest.raises(ValueError):
        to_robot_action(np.zeros(9))


def test_hold_action_holds_arm_and_stops_base():
    action = hold_action(_obs())
    assert [action[k] for k in ARM_KEYS] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert {k: action[k] for k in STOP_BASE} == STOP_BASE


def test_config_features_match_checkpoint_layout():
    cfg = make_config(Path("/nonexistent"), "new_embodiment")
    assert cfg.input_features["observation.state"].shape == (6,)
    assert cfg.output_features["action"].shape == (6,)
    assert cfg.input_features["observation.images.wrist"].shape == (3, 480, 640)
    assert cfg.dtype == torch.bfloat16


def test_parse_args_defaults():
    args = parse_args(["--ckpt", "/tmp/ckpt"])
    assert args.task == "Grab the cube" and args.replan_at == 8 and args.duration == 30.0


class _FakePolicy:
    """Returns a 16-step chunk whose rows are 100*call + step index, so tests can see which row runs."""

    def __init__(self, delay=0.0):
        self.calls, self.delay = 0, delay

    def predict_action_chunk(self, batch):
        time.sleep(self.delay)
        self.calls += 1
        return torch.arange(16, dtype=torch.float32)[:, None].repeat(1, 6) + 100 * self.calls


def _planner(delay=0.0):
    return ChunkPlanner(_FakePolicy(delay), preprocessor=lambda x: x, postprocessor=lambda x: x, task="t")


def test_planner_runs_chunk_in_order():
    planner = _planner()
    planner.request(_obs(), step=0)
    planner.collect(step=0, wait=True)
    assert [planner.next_action()[0] for _ in range(3)] == [100.0, 101.0, 102.0]
    assert planner.remaining() == 13
    planner.close()


def test_planner_skips_steps_that_passed_during_inference():
    planner = _planner()
    planner.request(_obs(), step=10)
    planner.collect(step=13, wait=True)  # arrived 3 steps after the observation it was computed from
    assert planner.next_action()[0] == 103.0
    planner.close()


def test_planner_holds_one_request_at_a_time_and_returns_none_when_empty():
    planner = _planner(delay=0.2)
    assert planner.next_action() is None
    planner.request(_obs(), step=0)
    planner.request(_obs(), step=0)  # ignored: one is already pending
    planner.collect(step=0)  # not done yet: nothing changes
    assert planner.next_action() is None
    planner.collect(step=0, wait=True)
    assert planner.policy.calls == 1
    planner.close()
