# !/usr/bin/env python

# Keyboard-only teleop for LeKiwi with live camera view: drives the base AND the arm with the keyboard,
# no leader arm needed (arm keys adapted from Ekumen-OS/lekiwi ArmTeleop, see keyboard_arm.py).
# The arm starts from the pose it has when the script starts.
#
# On the real robot, first run on the Raspberry Pi the command in lekiwi_setup.HOST_COMMAND.
# Then on the laptop:
#   python examples/lekiwi/teleoperate_keyboard.py          # real robot (lekiwi_setup.REAL_ROBOT_IP)
#   python examples/lekiwi/teleoperate_keyboard.py --sim    # MuJoCo sim (cube_grasp/sim_host.py)
#   python examples/lekiwi/teleoperate_keyboard.py --ip 192.168.x.y
#
# Base keys: w/s forward/back, a/d left/right, z/x rotate, r/f speed up/down.
# Arm keys:  t/g pan, y/h shoulder lift, u/j elbow, i/k wrist flex, o/l wrist roll, p/; gripper open/close.
# Quit: Ctrl+C in the terminal. Camera frames show up in the Rerun viewer window
# (needs `pip install -e ".[viz]"`).

import argparse
import time

from keyboard_arm import ARM_KEYS, HELP, clamp_pose, step_arm_pose
from lekiwi_setup import CAMERAS, KEYBOARD_ID, ROBOT_ID, add_target_args, resolve_ip

from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.teleoperators.keyboard.teleop_keyboard import KeyboardTeleop, KeyboardTeleopConfig
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

FPS = 30
FIRST_OBS_TIMEOUT_S = 5.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keyboard teleop (base + arm) for LeKiwi, real or simulated.")
    add_target_args(parser)
    return parser.parse_args()


def wait_for_arm_pose(robot: LeKiwiClient) -> dict[str, float]:
    """Polls until the host has sent the arm joint positions, so we never command an empty pose."""
    deadline = time.perf_counter() + FIRST_OBS_TIMEOUT_S
    while time.perf_counter() < deadline:
        observation = robot.get_observation()
        if all(joint in observation for joint in ARM_KEYS):
            return clamp_pose(observation)
        time.sleep(0.05)
    raise TimeoutError(f"No arm state from the robot host within {FIRST_OBS_TIMEOUT_S}s. Is the host running?")


def main():
    args = parse_args()
    remote_ip = resolve_ip(args)
    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=remote_ip, id=ROBOT_ID, cameras=CAMERAS))
    keyboard = KeyboardTeleop(KeyboardTeleopConfig(id=KEYBOARD_ID))

    robot.connect()
    keyboard.connect()
    if not robot.is_connected or not keyboard.is_connected:
        raise ValueError("Robot or keyboard is not connected!")

    init_rerun(session_name="lekiwi_keyboard_teleop")
    arm_pose = wait_for_arm_pose(robot)

    print(f"Keyboard teleop on {remote_ip}. Base: w/s/a/d move, z/x rotate, r/f speed. Ctrl+C to quit.")
    print(HELP)
    try:
        while True:
            t0 = time.perf_counter()
            observation = robot.get_observation()
            pressed_keys = keyboard.get_action()
            arm_pose = step_arm_pose(arm_pose, pressed_keys)
            base_action = robot._from_keyboard_to_base_action(pressed_keys)
            action = {**arm_pose, **base_action}
            robot.send_action(action)
            log_rerun_data(observation=observation, action=action)
            precise_sleep(max(1.0 / FPS - (time.perf_counter() - t0), 0.0))
    except KeyboardInterrupt:
        pass
    finally:
        robot.send_action({**arm_pose, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        keyboard.disconnect()
        robot.disconnect()


if __name__ == "__main__":
    main()
