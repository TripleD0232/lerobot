# !/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Replay a recorded LeKiwi episode on the real robot or in the MuJoCo sim: the arm first eases to the
# episode's first pose, then the recorded actions are sent at the dataset's FPS.
#
#   python examples/lekiwi/replay.py --sim --list              # show episodes of the sim dataset
#   python examples/lekiwi/replay.py --sim --episode 2         # replay episode 2 in the sim
#   python examples/lekiwi/replay.py --episode 0               # replay on the real robot
#
# In the sim, restart cube_grasp/sim_host.py first so the cubes are back where they were when recording.

import argparse
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from lekiwi_setup import CAMERAS, ROBOT_ID, add_target_args, resolve_ip

from lerobot.datasets import LeRobotDataset
from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.utils.constants import ACTION
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say

REAL_REPO_ID = "rll/lekiwi_grab_cube"
SIM_REPO_ID = "rll/lekiwi_grab_cube_sim"
STOP_BASE = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
RAMP_TIME_S = 2.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay a recorded LeKiwi episode (real or sim).")
    add_target_args(parser)
    parser.add_argument("--repo-id", default=None, help=f"Dataset id (default: {REAL_REPO_ID} / {SIM_REPO_ID}).")
    parser.add_argument("--root", type=Path, default=None, help="Dataset folder (default: HF cache).")
    parser.add_argument("--episode", type=int, default=0, help="Episode index to replay.")
    parser.add_argument("--list", action="store_true", help="List the dataset's episodes and exit.")
    return parser.parse_args()


def action_from_values(names: Sequence[str], values: Sequence[float]) -> dict[str, float]:
    if len(names) != len(values):
        raise ValueError(f"Action has {len(values)} values but the dataset declares {len(names)} names")
    return {name: float(value) for name, value in zip(names, values, strict=True)}


def ramp_to_pose(
    start: Mapping[str, float], target: Mapping[str, float], duration_s: float, fps: int
) -> list[dict[str, float]]:
    """Smooth arm trajectory from `start` to the arm joints of `target`, with the base stopped."""
    arm_target = {k: v for k, v in target.items() if k not in STOP_BASE}
    steps = max(1, round(duration_s * fps))
    trajectory = []
    for i in range(1, steps + 1):
        alpha = (i / steps) ** 2 * (3 - 2 * i / steps)  # smoothstep
        pose = {k: start.get(k, v) + (v - start.get(k, v)) * alpha for k, v in arm_target.items()}
        trajectory.append({**pose, **STOP_BASE})
    return trajectory


def list_episodes(dataset: LeRobotDataset) -> None:
    print(f"{dataset.repo_id}: {dataset.meta.total_episodes} episodes, {dataset.fps} FPS")
    for ep in range(dataset.meta.total_episodes):
        length = dataset.meta.episodes[ep]["length"]
        print(f"  episode {ep}: {length} frames ({length / dataset.fps:.1f}s)")


def send_at_fps(robot: LeKiwiClient, actions: Sequence[Mapping[str, float]], fps: int) -> None:
    for action in actions:
        t0 = time.perf_counter()
        robot.send_action(dict(action))
        robot.get_observation()  # keep draining observations from the host
        precise_sleep(max(1.0 / fps - (time.perf_counter() - t0), 0.0))


def main():
    args = parse_args()
    repo_id = args.repo_id or (SIM_REPO_ID if args.sim else REAL_REPO_ID)
    if args.list:
        list_episodes(LeRobotDataset(repo_id, root=args.root))
        return

    total = LeRobotDataset(repo_id, root=args.root).meta.total_episodes
    if not 0 <= args.episode < total:
        raise ValueError(f"--episode must be in [0, {total - 1}] for {repo_id}")
    dataset = LeRobotDataset(repo_id, root=args.root, episodes=[args.episode])
    names = dataset.features[ACTION]["names"]
    columns = dataset.select_columns(ACTION)
    actions = [action_from_values(names, columns[i][ACTION].tolist()) for i in range(dataset.num_frames)]

    remote_ip = resolve_ip(args)
    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=remote_ip, id=ROBOT_ID, cameras=CAMERAS))
    robot.connect()
    last_pose: dict[str, float] = {}
    try:
        if not robot.is_connected:
            raise ValueError("Robot is not connected!")
        start = {k: v for k, v in robot.get_observation().items() if k in actions[0] and k not in STOP_BASE}
        print(f"Replaying {repo_id} episode {args.episode} ({len(actions)} frames) on {remote_ip}")
        send_at_fps(robot, ramp_to_pose(start, actions[0], RAMP_TIME_S, dataset.fps), dataset.fps)
        log_say(f"Replaying episode {args.episode}")
        send_at_fps(robot, actions, dataset.fps)
        last_pose = {k: v for k, v in actions[-1].items() if k not in STOP_BASE}
    finally:
        if robot.is_connected:
            robot.send_action({**last_pose, **STOP_BASE})
            robot.disconnect()


if __name__ == "__main__":
    main()
