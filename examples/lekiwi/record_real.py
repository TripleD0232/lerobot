# !/usr/bin/env python

# Record teleoperated LeKiwi demonstrations on the REAL robot (Raspberry Pi host).
# The SO-101 leader arm drives the arm, the laptop keyboard drives the base.
#
# 1. On the Pi (ssh), start the host (command also in lekiwi_setup.HOST_COMMAND):
#      python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=rll_lekiwi --host.connection_time_s=3600 ...
#    connection_time_s is how long the host stays up (s); raise it for long sessions.
# 2. On the laptop:
#      python examples/lekiwi/record_real.py                              # 30 episodes, colors cycle
#      python examples/lekiwi/record_real.py --resume --num-episodes 20   # add 20 more to the same dataset
#      python examples/lekiwi/record_real.py --task "Grab the cube"       # one fixed task instead
#
# Nothing is recorded until you press a key: between episodes you can teleop freely to set up the scene.
# The instruction for each episode cycles through --colors and uses the same wording as the sim dataset
# (cube_grasp/task_spec.py), so real and sim data can be mixed. Prompts are printed in the terminal.
#
# Keys (laptop, caught in ANY window, so don't type elsewhere while recording):
#   Right arrow = start the next episode / finish and save the current one
#   Left arrow  = discard the current episode (it is recorded again)
#   Esc         = stop (everything saved so far is kept)
#   w/s/a/d z/x = drive the base
#
# Data goes to ~/.cache/huggingface/lerobot/<repo-id>; --push uploads it (private) to the Hugging Face Hub.

import argparse
import json
import socket
import sys
from collections.abc import Sequence
from pathlib import Path

from lekiwi_setup import CAMERAS, HOST_COMMAND, KEYBOARD_ID, LEADER_ID, LEADER_PORT, REAL_ROBOT_IP, ROBOT_ID
from record_grab_cube import create_dataset, run_phase

from lerobot.datasets import LeRobotDataset
from lerobot.processor import make_default_processors
from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.robots.lekiwi.config_lekiwi import LeKiwiHostConfig
from lerobot.teleoperators.keyboard import KeyboardTeleop, KeyboardTeleopConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.utils.keyboard_input import init_keyboard_listener
from lerobot.utils.visualization_utils import init_rerun

sys.path.insert(0, str(Path(__file__).resolve().parent / "cube_grasp"))
from task_spec import COLORS, canonical_instruction  # noqa: E402

DEFAULT_REPO_ID = "jjjff/lekiwi_grab_color_cube_real"
STOP_BASE = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
WAIT_FOREVER_S = 24 * 3600.0  # the wait between episodes ends only on a key press


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record teleoperated demonstrations on the real LeKiwi.")
    parser.add_argument("--ip", default=REAL_ROBOT_IP, help=f"Pi's IP (default: {REAL_ROBOT_IP}).")
    parser.add_argument(
        "--leader-port", default=LEADER_PORT, help=f"Leader arm port (default: {LEADER_PORT})."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--root", type=Path, default=None, help="Dataset folder (default: HF cache).")
    parser.add_argument("--num-episodes", type=int, default=30, help="Episodes to record in this session.")
    parser.add_argument(
        "--episode-time",
        type=float,
        default=60.0,
        help="Max seconds per episode (RIGHT ARROW ends it sooner).",
    )
    parser.add_argument(
        "--colors", nargs="+", default=list(COLORS), choices=COLORS, help="Target colors to cycle."
    )
    parser.add_argument(
        "--task", default=None, help="Fixed task text for every episode (overrides --colors)."
    )
    parser.add_argument("--resume", action="store_true", help="Append to an existing dataset.")
    parser.add_argument("--push", action="store_true", help="Upload to the Hub (private) at the end.")
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="No Rerun camera view (lighter loop if it can't keep 30 Hz).",
    )
    return parser.parse_args()


def episode_task(index: int, colors: Sequence[str], fixed_task: str | None) -> str:
    """Instruction for the episode with this (dataset-wide) index."""
    if fixed_task:
        return fixed_task
    return canonical_instruction(colors[index % len(colors)])


def host_reachable(ip: str, ports: Sequence[int], timeout_s: float) -> bool:
    """Whether a TCP connection to every port succeeds (the host's ZMQ sockets are listening)."""
    for port in ports:
        try:
            with socket.create_connection((ip, port), timeout=timeout_s):
                pass
        except OSError:
            return False
    return True


def check_host(ip: str) -> None:
    host = LeKiwiHostConfig()
    ports = [host.port_zmq_cmd, host.port_zmq_observations]
    if not host_reachable(ip, ports, timeout_s=3.0):
        raise SystemExit(
            f"Cannot reach the LeKiwi host at {ip} (ports {ports}).\n"
            f"  - Is the Pi on and on the same network?  ping {ip}\n"
            f"  - Is the host running on the Pi? Start it with:\n      {HOST_COMMAND}"
        )


def stop_base(robot: LeKiwiClient) -> None:
    """Stops the wheels while holding the arm where it is."""
    try:
        arm = {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}
        robot.send_action({**arm, **STOP_BASE})
    except Exception as e:  # cleanup must go on even if the link is already gone
        print(f"Could not send the stop command: {e}")


def dataset_root(repo_id: str, root: Path | None) -> Path:
    """Where the dataset lives on disk: --root, or the Hugging Face cache."""
    return Path(root) if root is not None else HF_LEROBOT_HOME / repo_id


def check_dataset_choice(root: Path, resume: bool) -> None:
    """Exits with a clear message when --resume does not match whether the dataset already exists."""
    info = root / "meta" / "info.json"
    if info.exists() and not resume:
        episodes = json.loads(info.read_text()).get("total_episodes", "?")
        raise SystemExit(
            f"A dataset already exists at {root} ({episodes} episodes).\n"
            "  - add --resume to record more episodes into it, or\n"
            "  - pass another --repo-id to start a new dataset."
        )
    if resume and not info.exists():
        raise SystemExit(f"No dataset at {root}: nothing to resume. Drop --resume to create it.")


def open_dataset(robot: LeKiwiClient, args: argparse.Namespace) -> LeRobotDataset:
    if args.resume:
        return LeRobotDataset.resume(args.repo_id, root=args.root, image_writer_threads=4)
    return create_dataset(robot, args.repo_id, args.root)


def after_episode(events: dict) -> str:
    """'discard' if Left arrow was pressed during the episode, else 'save' (Esc keeps what was recorded)."""
    return "discard" if events["rerecord_episode"] else "save"


def clear_flags(events: dict) -> None:
    """Resets the per-episode key flags in place (the keyboard listener holds this dict); keeps Esc."""
    events["exit_early"] = False
    events["rerecord_episode"] = False


def wait_for_start(robot, events, processors, teleops, task: str, display: bool = True) -> None:
    """Teleop without recording until Right arrow (start) or Esc (quit); Left arrow is ignored here."""
    while not events["stop_recording"]:
        clear_flags(events)
        run_phase(robot, events, processors, teleops, None, WAIT_FOREVER_S, task, display)
        if not events["rerecord_episode"]:
            return


def record_session(robot, events, teleops, dataset, args) -> int:
    """Records up to args.num_episodes episodes, each started by a key press; returns how many were saved."""
    processors = make_default_processors()
    display = not args.no_display
    recorded = 0
    while recorded < args.num_episodes and not events["stop_recording"]:
        index = dataset.meta.total_episodes
        task = episode_task(index, args.colors, args.task)
        print()
        print(f"===== Next: episode {index} ({recorded + 1}/{args.num_episodes}): {task} =====")
        print("Set up the scene (teleop works). Press RIGHT ARROW to start recording, ESC to quit.")
        wait_for_start(robot, events, processors, teleops, task, display)
        if events["stop_recording"]:
            break

        clear_flags(events)
        print(f"RECORDING: {task}  (RIGHT = finish and save, LEFT = discard, max {args.episode_time:.0f}s)")
        run_phase(robot, events, processors, teleops, dataset, args.episode_time, task, display)

        if after_episode(events) == "discard":
            dataset.clear_episode_buffer()
            print(f"Discarded; episode {index} will be recorded again.")
            clear_flags(events)
            continue
        dataset.save_episode()
        recorded += 1
        print(f"Saved episode {index}.")
    return recorded


def main():
    args = parse_args()
    check_dataset_choice(dataset_root(args.repo_id, args.root), args.resume)
    check_host(args.ip)

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=args.ip, id=ROBOT_ID, cameras=CAMERAS))
    leader_arm = SO101Leader(SO101LeaderConfig(port=args.leader_port, id=LEADER_ID))
    keyboard = KeyboardTeleop(KeyboardTeleopConfig(id=KEYBOARD_ID))
    robot.connect()
    leader_arm.connect()
    keyboard.connect()
    # Only now, so a failed connection doesn't leave an empty dataset folder behind.
    dataset = open_dataset(robot, args)
    print(f"Dataset {args.repo_id} at {dataset.root}: {dataset.meta.total_episodes} episodes so far")
    listener, events = init_keyboard_listener()
    if not args.no_display:
        init_rerun(session_name="lekiwi_record_real")

    recorded = 0
    try:
        recorded = record_session(robot, events, [leader_arm, keyboard], dataset, args)
    finally:
        print("Stopping...")
        if dataset.has_pending_frames():
            dataset.clear_episode_buffer()
        if robot.is_connected:
            stop_base(robot)
            robot.disconnect()
        leader_arm.disconnect()
        keyboard.disconnect()
        listener.stop()
        dataset.finalize()
        print(f"Saved {recorded} new episodes ({dataset.meta.total_episodes} total) to {dataset.root}")
        if args.push and recorded > 0:
            dataset.push_to_hub(private=True, tags=["lekiwi", "real", "teleop"])


if __name__ == "__main__":
    main()
