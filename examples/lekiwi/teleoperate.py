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

# Teleop LeKiwi with the SO-101 leader arm (arm) + laptop keyboard (base), real robot or MuJoCo sim.
#
#   python examples/lekiwi/teleoperate.py                 # real robot (lekiwi_setup.REAL_ROBOT_IP)
#   python examples/lekiwi/teleoperate.py --sim           # sim: start examples/lekiwi/cube_grasp/sim_host.py first
#   python examples/lekiwi/teleoperate.py --ip 192.168.x.y --leader-port COM13
#
# On the real robot, first run on the Raspberry Pi the command in lekiwi_setup.HOST_COMMAND.
# Base keys: w/s forward/back, a/d left/right, z/x rotate, r/f speed up/down. Ctrl+C to quit.

import argparse
import time

from lekiwi_setup import CAMERAS, KEYBOARD_ID, LEADER_ID, LEADER_PORT, ROBOT_ID, add_target_args, resolve_ip

from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.teleoperators.keyboard.teleop_keyboard import KeyboardTeleop, KeyboardTeleopConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

FPS = 30
STOP_BASE = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LeKiwi teleop: leader arm for the arm, keyboard for the base.")
    add_target_args(parser)
    parser.add_argument("--leader-port", default=LEADER_PORT, help=f"Leader arm serial port (default: {LEADER_PORT}).")
    return parser.parse_args()


def main():
    args = parse_args()
    remote_ip = resolve_ip(args)
    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=remote_ip, id=ROBOT_ID, cameras=CAMERAS))
    leader_arm = SO101Leader(SO101LeaderConfig(port=args.leader_port, id=LEADER_ID))
    keyboard = KeyboardTeleop(KeyboardTeleopConfig(id=KEYBOARD_ID))

    # On the real robot the host must already be running on the Pi; in sim, sim_host.py.
    robot.connect()
    leader_arm.connect()
    keyboard.connect()
    if not robot.is_connected or not leader_arm.is_connected or not keyboard.is_connected:
        raise ValueError("Robot or teleop is not connected!")

    init_rerun(session_name="lekiwi_teleop")
    print(f"Teleop on {remote_ip}: leader arm -> arm, w/s/a/d/z/x/r/f -> base. Ctrl+C to quit.")

    arm_action: dict[str, float] = {}
    try:
        while True:
            t0 = time.perf_counter()
            observation = robot.get_observation()
            arm_action = {f"arm_{k}": v for k, v in leader_arm.get_action().items()}
            base_action = robot._from_keyboard_to_base_action(keyboard.get_action())
            action = {**arm_action, **base_action}
            robot.send_action(action)
            log_rerun_data(observation=observation, action=action)
            precise_sleep(max(1.0 / FPS - (time.perf_counter() - t0), 0.0))
    except KeyboardInterrupt:
        pass
    finally:
        if arm_action:
            robot.send_action({**arm_action, **STOP_BASE})
        keyboard.disconnect()
        leader_arm.disconnect()
        robot.disconnect()


if __name__ == "__main__":
    main()
