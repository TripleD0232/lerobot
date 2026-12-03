"""Settings shared by the LeKiwi example scripts: robot/leader ids, IPs, cameras and the --ip/--sim options.

Edit here once instead of in every script.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lerobot.cameras import Cv2Rotation
from lerobot.cameras.opencv import OpenCVCameraConfig

REAL_ROBOT_IP = "192.168.11.109"
SIM_IP = "127.0.0.1"  # examples/lekiwi/cube_grasp/sim_host.py
ROBOT_ID = "rll_lekiwi"
LEADER_PORT = "COM13"
LEADER_ID = "rll_leader_arm"
KEYBOARD_ID = "my_laptop_keyboard"

# Must match the host's --robot.cameras (names and width/height). The host opens the devices;
# the client only uses names and shapes, but the paths are kept in sync for clarity.
CAMERAS = {
    "front": OpenCVCameraConfig(
        index_or_path=Path("/dev/video0"),
        fps=30,
        width=640,
        height=480,
        fourcc="MJPG",
        rotation=Cv2Rotation.NO_ROTATION,
    ),
    "wrist": OpenCVCameraConfig(
        index_or_path=Path("/dev/video2"),
        fps=30,
        width=640,
        height=480,
        fourcc="MJPG",
        rotation=Cv2Rotation.NO_ROTATION,
    ),
}

HOST_COMMAND = (
    "python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=rll_lekiwi --host.connection_time_s=3600 "
    "--robot.cameras='{\"front\": {\"type\": \"opencv\", \"index_or_path\": \"/dev/video0\", \"width\": 640, "
    "\"height\": 480, \"fps\": 30, \"fourcc\": \"MJPG\", \"rotation\": 0}, \"wrist\": {\"type\": \"opencv\", "
    "\"index_or_path\": \"/dev/video2\", \"width\": 640, \"height\": 480, \"fps\": 30, \"fourcc\": \"MJPG\", "
    "\"rotation\": 0}}'"
)


def add_target_args(parser: argparse.ArgumentParser) -> None:
    """Adds mutually exclusive --ip / --sim options choosing which LeKiwi host to connect to."""
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--ip", default=REAL_ROBOT_IP, help=f"Robot host IP (default: {REAL_ROBOT_IP}).")
    target.add_argument("--sim", action="store_true", help=f"Connect to the MuJoCo sim host at {SIM_IP}.")


def resolve_ip(args: argparse.Namespace) -> str:
    return SIM_IP if args.sim else args.ip
